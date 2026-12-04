"""Hardened resumable experiment orchestrator with structured Mission 05 gate, full immutability,
cgroup/RAM-aware resource guards, granular scientific statuses, and privacy firewall (Mission 04E).

Residual fixes applied over Mission 04C:
- M04D-02: Structured validate_mission_05_receipt() rejecting minimal 2-field receipts and
  single-step GPU verifier outputs; requires mission_id, consolidated receipt_type, pipeline
  version/SHA-256, config SHA-256, environment, CUDA equivalence, mandatory tests, smoke tests,
  benchmarks, and explicit human authorization.
- M04D-03: Comprehensive immutable fingerprint in RunConfig covering search_plan SHA-256, data
  hashes, hardware/solver/backend/GRU/temporal/cohort/sampling/seed/family/ablation/policy
  configuration, code SHA-256, and dependency versions; blocks checkpoint reuse on any drift.
- M04D-04: Explicit separation of technical_status and scientific_status across COMPLETED,
  PARTIALLY_COMPLETED, NOT_TRAINABLE, NOT_EXECUTED, SCIENTIFIC_FAILURE, TECHNICAL_FAILURE;
  refuses PASS when required steps are absent or scientific_status != COMPLETED.
- M04D-07: Linux cgroup v1/v2 + host RAM detection, configurable auto/explicit memory cap,
  soft warning & hard progressive guard, pre-load resource & disk verification, telemetry logging.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import fcntl
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import __version__ as PACKAGE_VERSION
from .constants import (
    FORBIDDEN_EXPORT_KEYS,
    STATUS_COMPLETED,
    STATUS_PARTIALLY_COMPLETED,
    STATUS_SCIENTIFIC_FAILURE,
    STATUS_TECHNICAL_FAILURE,
    VALID_SCIENTIFIC_STATUSES,
    PrivacyViolationError,
)


SECRET_REGEXES = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{32,}"),
)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def compute_pipeline_code_sha256() -> str:
    """Deterministic SHA-256 digest of all Python source files in digital_4739767_m4 (M04D-02, M04D-03)."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pkg_dir.glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def collect_software_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "package_version": PACKAGE_VERSION,
        "python": platform.python_version(),
    }
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "xgboost", "lightgbm", "PyYAML"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def detect_system_memory_limits() -> dict:
    """Detect host RAM and Linux cgroup v2/v1 memory limits without assuming 8192 MiB suffices (M04D-07)."""
    host_ram_bytes: int | None = None
    cgroup_limit_bytes: int | None = None
    cgroup_version: str | None = None

    sys_name = platform.system()
    if sys_name == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for ln in meminfo.read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    host_ram_bytes = int(ln.split()[1]) * 1024
                    break
        # Cgroup v2
        cg2 = Path("/sys/fs/cgroup/memory.max")
        if cg2.is_file():
            raw = cg2.read_text().strip()
            if raw.isdigit():
                val = int(raw)
                if 0 < val < (1 << 60):
                    cgroup_limit_bytes = val
                    cgroup_version = "v2"
        # Cgroup v1 fallback
        if cgroup_limit_bytes is None:
            cg1 = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            if cg1.is_file():
                raw = cg1.read_text().strip()
                if raw.isdigit():
                    val = int(raw)
                    if 0 < val < (1 << 60):
                        cgroup_limit_bytes = val
                        cgroup_version = "v1"
    elif sys_name == "Darwin":
        try:
            proc = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True)
            host_ram_bytes = int(proc.stdout.strip())
        except Exception:
            pass

    if host_ram_bytes is None and hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                host_ram_bytes = int(pages) * int(page_size)
        except Exception:
            pass

    effective_bytes = host_ram_bytes
    if cgroup_limit_bytes is not None:
        effective_bytes = min(effective_bytes, cgroup_limit_bytes) if effective_bytes is not None else cgroup_limit_bytes

    def _to_mib(b: int | None) -> float | None:
        return round(b / (1024 ** 2), 2) if b is not None else None

    return {
        "platform": sys_name,
        "host_ram_mib": _to_mib(host_ram_bytes),
        "cgroup_version": cgroup_version,
        "cgroup_limit_mib": _to_mib(cgroup_limit_bytes),
        "effective_ram_limit_mib": _to_mib(effective_bytes),
    }


def collect_resource_snapshot(work_dir: Path) -> dict:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    disk_target = work_dir if work_dir.exists() else work_dir.parent
    while not disk_target.exists() and disk_target != disk_target.parent:
        disk_target = disk_target.parent
    disk = shutil.disk_usage(disk_target)
    max_rss_bytes = int(usage.ru_maxrss) if platform.system() == "Darwin" else int(usage.ru_maxrss * 1024)
    mem_limits = detect_system_memory_limits()
    max_rss_mib = round(max_rss_bytes / (1024 ** 2), 2)
    eff_ram = mem_limits["effective_ram_limit_mib"]
    snap = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "process_max_rss_mib": max_rss_mib,
        "memory_limits": mem_limits,
        "rss_fraction_of_effective_ram": round(max_rss_mib / eff_ram, 4) if eff_ram and eff_ram > 0 else None,
        "user_cpu_seconds": round(float(usage.ru_utime), 3),
        "sys_cpu_seconds": round(float(usage.ru_stime), 3),
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
        "disk_total_gib": round(disk.total / (1024 ** 3), 2),
        "gpu": {"available": False},
    }
    try:
        import torch

        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            snap["gpu"] = {
                "available": True,
                "device_name": prop.name,
                "total_vram_mib": round(prop.total_memory / (1024 ** 2), 2),
                "allocated_vram_mib": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
                "max_allocated_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
                "torch_cuda": torch.version.cuda,
            }
    except Exception:
        pass
    return snap


def scan_export_payload_for_privacy(payload: Any, path_prefix: str = "$") -> list[dict]:
    """Recursively inspect export payloads to block individual data or secret leakage (M04-14)."""
    violations: list[dict] = []

    def _walk(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                k_low = ks.lower()
                if k_low in FORBIDDEN_EXPORT_KEYS:
                    violations.append({"location": f"{loc}.{ks}", "reason": f"forbidden_individual_key:{ks}"})
                _walk(v, f"{loc}.{ks}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{loc}[{idx}]")
        elif isinstance(obj, str):
            for rx in SECRET_REGEXES:
                if rx.search(obj):
                    violations.append({"location": loc, "reason": "secret_token_pattern"})
                    break

    _walk(payload, path_prefix)
    return violations


def validate_mission_05_receipt(
    receipt: dict,
    *,
    expected_pipeline_version: str = PACKAGE_VERSION,
    expected_pipeline_sha256: str | None = None,
    expected_search_plan_sha256: str | None = None,
) -> dict:
    """Strictly validate a consolidated Mission 05 ENSET acceptance receipt (fixes M04D-02).

    Explicitly rejects minimal {"status": "PASS", "cuda_equivalence": "PASS"} dicts
    and rejects single-step verify_enset_environment.py GPU outputs.
    """
    if not isinstance(receipt, dict):
        raise PermissionError("Mission 05 acceptance receipt must be a JSON object.")

    errors: list[str] = []

    if receipt.get("receipt_type") != "mission_05_consolidated_acceptance":
        errors.append("receipt_type must be 'mission_05_consolidated_acceptance' (single-step GPU checks cannot unlock training).")
    if str(receipt.get("mission_id", "")) != "05":
        errors.append("mission_id must be '05'.")
    if receipt.get("overall_status") != "PASS":
        errors.append("overall_status must be 'PASS'.")

    # 1. Pipeline identity & digest
    pipe = receipt.get("pipeline_identity")
    if not isinstance(pipe, dict):
        errors.append("Missing pipeline_identity block.")
    else:
        if pipe.get("version") != expected_pipeline_version:
            errors.append(f"pipeline_identity.version mismatch: got {pipe.get('version')!r}, expected {expected_pipeline_version!r}.")
        p_sha = str(pipe.get("pipeline_sha256", ""))
        if not HEX64_RE.match(p_sha):
            errors.append("pipeline_identity.pipeline_sha256 must be a valid 64-hex SHA-256.")
        elif expected_pipeline_sha256 is not None and p_sha != expected_pipeline_sha256:
            errors.append("pipeline_identity.pipeline_sha256 does not match current pipeline code digest.")

    # 2. Validated config identity
    vcfg = receipt.get("validated_config")
    if not isinstance(vcfg, dict):
        errors.append("Missing validated_config block.")
    else:
        sp_sha = str(vcfg.get("search_plan_sha256", ""))
        pr_sha = str(vcfg.get("protocol_sha256", ""))
        if not HEX64_RE.match(sp_sha):
            errors.append("validated_config.search_plan_sha256 must be a valid 64-hex SHA-256.")
        elif expected_search_plan_sha256 is not None and sp_sha != expected_search_plan_sha256:
            errors.append("validated_config.search_plan_sha256 does not match loaded search plan.")
        if not HEX64_RE.match(pr_sha):
            errors.append("validated_config.protocol_sha256 must be a valid 64-hex SHA-256.")

    # 3. Environment validation
    env = receipt.get("environment_validation")
    if not isinstance(env, dict):
        errors.append("Missing environment_validation block.")
    else:
        if env.get("status") != "PASS":
            errors.append("environment_validation.status must be 'PASS'.")
        if env.get("platform") != "Linux":
            errors.append("environment_validation.platform must be 'Linux'.")
        if not str(env.get("python", "")).startswith("3.12"):
            errors.append("environment_validation.python must be 3.12.x.")

    # 4. CUDA validation
    cuda = receipt.get("cuda_validation")
    if not isinstance(cuda, dict):
        errors.append("Missing cuda_validation block.")
    else:
        if cuda.get("status") != "PASS" or cuda.get("cuda_equivalence") != "PASS":
            errors.append("cuda_validation must report status='PASS' and cuda_equivalence='PASS'.")
        nb_err = cuda.get("neighbors_max_abs_diff")
        als_err = cuda.get("als_score_max_abs_diff")
        if not isinstance(nb_err, (int, float)) or float(nb_err) > 1e-12:
            errors.append("cuda_validation.neighbors_max_abs_diff missing or exceeds 1e-12.")
        if not isinstance(als_err, (int, float)) or float(als_err) > 1e-5:
            errors.append("cuda_validation.als_score_max_abs_diff missing or exceeds 1e-5.")

    # 5. Mandatory tests
    mtests = receipt.get("mandatory_tests")
    if not isinstance(mtests, dict):
        errors.append("Missing mandatory_tests block.")
    else:
        if mtests.get("status") != "PASS" or int(mtests.get("failed", -1)) != 0 or int(mtests.get("passed", 0)) < 51:
            errors.append("mandatory_tests must report status='PASS', failed=0, passed>=51.")

    # 6. Smoke tests
    smk = receipt.get("smoke_tests")
    if not isinstance(smk, dict):
        errors.append("Missing smoke_tests block.")
    else:
        if smk.get("status") != "PASS" or smk.get("dry_run") != "PASS" or smk.get("synthetic_e2e") != "PASS":
            errors.append("smoke_tests must report status='PASS', dry_run='PASS', and synthetic_e2e='PASS'.")

    # 7. Benchmarks validation
    bench = receipt.get("benchmarks_validation")
    if not isinstance(bench, dict):
        errors.append("Missing benchmarks_validation block.")
    else:
        scales = set(bench.get("scales_completed", []) or [])
        if bench.get("status") != "PASS" or not {"large_cpu", "representative_enset"}.issubset(scales):
            errors.append("benchmarks_validation must report status='PASS' with scales_completed including 'large_cpu' and 'representative_enset'.")
        if bench.get("cuda_executed") is not True:
            errors.append("benchmarks_validation.cuda_executed must be True.")

    # 8. Explicit human authorization
    auth = receipt.get("human_authorization")
    if not isinstance(auth, dict):
        errors.append("Missing human_authorization block.")
    else:
        if auth.get("approved") is not True:
            errors.append("human_authorization.approved must be True.")
        if not str(auth.get("approver_name", "")).strip():
            errors.append("human_authorization.approver_name must be non-empty.")
        if not str(auth.get("approved_at_utc", "")).strip():
            errors.append("human_authorization.approved_at_utc must be non-empty.")
        if auth.get("approval_scope") != "mission_06_santander_scientific_training":
            errors.append("human_authorization.approval_scope must be 'mission_06_santander_scientific_training'.")

    if errors:
        raise PermissionError(
            "Mission 05 consolidated acceptance receipt rejected: " + "; ".join(errors)
        )
    return {
        "status": "PASS",
        "mission_id": "05",
        "approver_name": str(auth["approver_name"]).strip(),
        "approved_at_utc": str(auth["approved_at_utc"]).strip(),
        "pipeline_sha256": pipe["pipeline_sha256"],
        "search_plan_sha256": vcfg["search_plan_sha256"],
    }


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    stage: str
    mode: str = "synthetic_smoke"   # "synthetic_smoke" | "enset_benchmark" | "scientific_training"
    seed: int = 42
    max_memory_mib: int | None = None        # None => auto-configured from detected RAM/cgroup (M04D-07)
    soft_memory_ratio: float = 0.75
    min_free_disk_gib: float = 1.0
    expected_input_hashes: dict[str, str] = field(default_factory=dict)
    required_steps: tuple[str, ...] = ()
    allow_scientific_training: bool = False
    enset_mission_05_receipt_path: str | None = None
    # M04D-03 comprehensive immutability fields
    search_plan_sha256: str | None = None
    pipeline_version: str = PACKAGE_VERSION
    pipeline_code_sha256: str = field(default_factory=compute_pipeline_code_sha256)
    dependency_versions: dict[str, str | None] = field(default_factory=collect_software_versions)
    runtime_fingerprint: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2, ensure_ascii=False) + "\n"

    def config_sha256(self) -> str:
        return sha256_bytes(self.canonical_json().encode("utf-8"))


class ExperimentOrchestrator:
    """Manages locked concurrent access, cgroup/RAM guards, hierarchical checkpoints, and privacy exports."""

    def __init__(self, run_dir: Path, config: RunConfig):
        self.run_dir = Path(run_dir).resolve()
        self.config = config
        self.config_path = self.run_dir / "run_config.immutable.json"
        self.state_path = self.run_dir / "checkpoint_state.json"
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.metrics_log_path = self.run_dir / "execution_telemetry.jsonl"
        self.aggregate_export_path = self.run_dir / "aggregate_outputs.json"
        self.migration_audit_path = self.run_dir / "MIGRATION_AUDIT_REPORT.json"
        self.lock_path = self.run_dir / ".run.lock"
        self._lock_fh = None
        self._state_lock = threading.Lock()
        self.memory_warnings: list[dict] = []

    def resolve_effective_memory_cap_mib(self) -> float | None:
        """Resolve effective hard memory cap from explicit config or 85% of detected cgroup/host RAM."""
        if self.config.max_memory_mib is not None:
            return float(self.config.max_memory_mib)
        eff = detect_system_memory_limits().get("effective_ram_limit_mib")
        if eff is None or eff <= 0:
            return None
        return round(0.85 * float(eff), 2)

    def acquire_lock(self) -> None:
        """Acquire exclusive non-blocking OS flock preventing concurrent writers (M04-14)."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(
                f"Concurrent execution blocked: run directory '{self.run_dir}' is already locked by another process."
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        fh.flush()
        self._lock_fh = fh

    def release_lock(self) -> None:
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_fh.close()
                self._lock_fh = None

    def __enter__(self) -> "ExperimentOrchestrator":
        self.acquire_lock()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release_lock()

    def enforce_memory_limit(self, stage_label: str = "check") -> dict:
        """Enforce progressive soft warning & hard stop based on explicit or detected cgroup/RAM cap (M04D-07)."""
        snap = collect_resource_snapshot(self.run_dir)
        cap_mib = self.resolve_effective_memory_cap_mib()
        snap["configured_or_auto_cap_mib"] = cap_mib
        rss = float(snap["process_max_rss_mib"])
        if cap_mib is not None and cap_mib > 0:
            ratio = rss / cap_mib
            snap["rss_fraction_of_cap"] = round(ratio, 4)
            if rss > cap_mib:
                raise MemoryError(
                    f"[{stage_label}] Process RSS ({rss} MiB) exceeds effective memory cap ({cap_mib} MiB)."
                )
            if ratio >= float(self.config.soft_memory_ratio):
                self.memory_warnings.append(
                    {
                        "stage": stage_label,
                        "rss_mib": rss,
                        "cap_mib": cap_mib,
                        "ratio": round(ratio, 4),
                        "timestamp_utc": snap["timestamp_utc"],
                    }
                )
        return snap

    def check_preflight_resources(self, estimated_required_ram_mib: float | None = None) -> dict:
        """Verify RAM/cgroup limits and free disk space BEFORE loading large panels (M04D-07)."""
        snap = self.enforce_memory_limit(stage_label="preflight")
        if snap["disk_free_gib"] < float(self.config.min_free_disk_gib):
            raise RuntimeError(
                f"Insufficient free disk space: {snap['disk_free_gib']} GiB < {self.config.min_free_disk_gib} GiB."
            )
        cap_mib = snap.get("configured_or_auto_cap_mib")
        if estimated_required_ram_mib is not None and cap_mib is not None:
            if float(estimated_required_ram_mib) > float(cap_mib):
                raise MemoryError(
                    f"Preflight rejected: estimated requirement ({estimated_required_ram_mib} MiB) > effective cap ({cap_mib} MiB)."
                )
        return snap

    def _check_scientific_training_gate(self) -> dict | None:
        if self.config.mode != "scientific_training":
            return None
        if not self.config.allow_scientific_training:
            raise PermissionError(
                "Real Santander scientific_training is locked until Mission 05 ENSET consolidated validation passes and explicit human approval is provided."
            )
        if not self.config.enset_mission_05_receipt_path:
            raise PermissionError(
                "Real Santander scientific_training requires enset_mission_05_receipt_path pointing to a verified consolidated Mission 05 acceptance receipt."
            )
        rpath = Path(self.config.enset_mission_05_receipt_path)
        if not rpath.is_file():
            raise PermissionError(f"Mission 05 acceptance receipt not found: {rpath}")
        try:
            receipt = json.loads(rpath.read_text())
        except Exception as exc:
            raise PermissionError(f"Mission 05 acceptance receipt unreadable JSON: {rpath}") from exc
        return validate_mission_05_receipt(
            receipt,
            expected_pipeline_version=self.config.pipeline_version,
            expected_pipeline_sha256=self.config.pipeline_code_sha256,
            expected_search_plan_sha256=self.config.search_plan_sha256,
        )

    def initialize_or_resume(self) -> dict:
        self._check_scientific_training_gate()
        if self._lock_fh is None:
            self.acquire_lock()
        self.check_preflight_resources()
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        cfg_text = self.config.canonical_json()
        cfg_hash = self.config.config_sha256()
        sw = collect_software_versions()

        if self.config_path.is_file():
            existing_text = self.config_path.read_text()
            if sha256_bytes(existing_text.encode("utf-8")) != cfg_hash:
                raise RuntimeError(
                    "Immutable run_config.immutable.json differs from requested RunConfig (config, plan, hardware, policy, code, or dependency drift); refusing checkpoint reuse."
                )
            state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else self._new_state(cfg_hash, sw)
            if state.get("config_sha256") != cfg_hash:
                raise RuntimeError("Checkpoint state config_sha256 mismatch; refusing resume.")
            state["resume_count"] = int(state.get("resume_count", 0)) + 1
            state["last_resumed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state["last_resume_software_versions"] = sw
            atomic_write_json(self.state_path, state)
            return state

        self.config_path.write_text(cfg_text)
        state = self._new_state(cfg_hash, sw)
        atomic_write_json(self.state_path, state)
        return state

    def _new_state(self, cfg_hash: str, sw: dict) -> dict:
        return {
            "run_id": self.config.run_id,
            "stage": self.config.stage,
            "mode": self.config.mode,
            "config_sha256": cfg_hash,
            "pipeline_code_sha256": self.config.pipeline_code_sha256,
            "search_plan_sha256": self.config.search_plan_sha256,
            "software_versions": sw,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "resume_count": 0,
            "completed_steps": {},
            "status": "INITIALIZED",
            "scientific_status": "NOT_EXECUTED",
        }

    def validate_inputs(self, base_dir: Path | None = None) -> dict:
        snap = self.check_preflight_resources()
        checked = {}
        for rel_or_abs, expected_sha in self.config.expected_input_hashes.items():
            p = Path(rel_or_abs)
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            if not p.is_file():
                raise FileNotFoundError(f"Required input file missing: {p}")
            actual = sha256_file(p)
            if actual != expected_sha:
                raise RuntimeError(f"Input SHA-256 mismatch for {p}: expected {expected_sha}, got {actual}")
            checked[str(rel_or_abs)] = actual
        return {"status": "PASS", "checked_inputs": checked, "resources": snap}

    @staticmethod
    def checkpoint_key(
        stage: str,
        origin: int | str | None = None,
        family: str | None = None,
        config_id: str | None = None,
        seed: int | None = None,
    ) -> str:
        parts = [str(stage)]
        if origin is not None:
            parts.append(f"orig_{origin}")
        if family is not None:
            parts.append(f"fam_{family}")
        if config_id is not None:
            parts.append(f"cfg_{config_id}")
        if seed is not None:
            parts.append(f"seed_{seed}")
        return "__".join(parts)

    def _verify_migrated_checkpoint(self, key: str, saved: dict, cur_cfg_sha: str) -> None:
        """Strictly verify migrated checkpoint against target RunConfig and MIGRATION_AUDIT_REPORT.json (Phase G)."""
        prov = saved.get("migration_provenance")
        if not isinstance(prov, dict):
            raise RuntimeError(f"Migrated checkpoint '{key}' missing migration_provenance metadata.")
        if saved.get("config_sha256") != cur_cfg_sha or saved.get("pipeline_code_sha256") != self.config.pipeline_code_sha256:
            raise RuntimeError(f"Migrated checkpoint '{key}' target config/code SHA-256 mismatch.")
        if not self.migration_audit_path.is_file():
            raise RuntimeError(f"Migrated checkpoint '{key}' rejected: MIGRATION_AUDIT_REPORT.json missing in run_dir.")
        actual_audit_sha = sha256_file(self.migration_audit_path)
        if prov.get("migration_audit_sha256") != actual_audit_sha:
            raise RuntimeError(f"Migrated checkpoint '{key}' rejected: MIGRATION_AUDIT_REPORT.json SHA-256 mismatch.")
        audit = json.loads(self.migration_audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "PASS" or audit.get("target_config_sha256") != cur_cfg_sha:
            raise RuntimeError(f"Migrated checkpoint '{key}' rejected: audit report invalid or target config mismatch.")
        mig_map = audit.get("migrated_checkpoints", {})
        if key not in mig_map:
            raise RuntimeError(f"Migrated checkpoint '{key}' is not authorized in MIGRATION_AUDIT_REPORT.json.")
        if mig_map[key].get("source_checkpoint_sha256") != prov.get("source_checkpoint_sha256"):
            raise RuntimeError(f"Migrated checkpoint '{key}' source_checkpoint_sha256 does not match audit report.")

    def run_step(
        self,
        step_name: str,
        fn: Callable[[], dict],
        *,
        origin: int | str | None = None,
        family: str | None = None,
        config_id: str | None = None,
        seed: int | None = None,
        input_digest: str | None = None,
    ) -> dict:
        """Execute a checkpointed hierarchical step; refuse reuse on ANY config/code/input drift (M04-13, M04D-03, Phase G)."""
        key = self.checkpoint_key(step_name, origin=origin, family=family, config_id=config_id, seed=seed)
        ckpt_file = self.checkpoints_dir / f"{key}.json"
        cur_cfg_sha = self.config.config_sha256()

        with self._state_lock:
            state = json.loads(self.state_path.read_text())
            if key in state["completed_steps"] and ckpt_file.is_file():
                saved = json.loads(ckpt_file.read_text())
                ptype = saved.get("provenance_type", "NATIVE")
                if ptype == "MIGRATED_FROM_M04E_VERIFIED":
                    self._verify_migrated_checkpoint(key, saved, cur_cfg_sha)
                else:
                    if saved.get("config_sha256") != cur_cfg_sha or saved.get("pipeline_code_sha256") != self.config.pipeline_code_sha256:
                        raise RuntimeError(f"Checkpoint config/code digest mismatch on resume for {key}; refusing reuse.")
                if saved.get("status") == "PASS":
                    if input_digest is None or saved.get("input_digest") == input_digest:
                        return saved
                    raise RuntimeError(f"Checkpoint input_digest mismatch on resume for {key}.")

        res_before = self.enforce_memory_limit(stage_label=f"{key}:before")
        t0 = time.perf_counter()
        payload = fn()
        elapsed = round(time.perf_counter() - t0, 4)
        res_after = self.enforce_memory_limit(stage_label=f"{key}:after")

        violations = scan_export_payload_for_privacy(payload, path_prefix=f"checkpoint.{key}")
        if violations:
            raise PrivacyViolationError(f"Privacy firewall blocked checkpoint '{key}': {violations[:5]}")

        record = {
            "key": key,
            "step": step_name,
            "hierarchy": {"origin": origin, "family": family, "config_id": config_id, "seed": seed},
            "provenance_type": "NATIVE",
            "status": "PASS",
            "config_sha256": cur_cfg_sha,
            "pipeline_code_sha256": self.config.pipeline_code_sha256,
            "input_digest": input_digest,
            "software_versions": collect_software_versions(),
            "elapsed_seconds": elapsed,
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "max_rss_mib": res_after["process_max_rss_mib"],
            "result": payload,
        }
        with self._state_lock:
            atomic_write_json(ckpt_file, record)
            state = json.loads(self.state_path.read_text())
            state["completed_steps"][key] = {
                "status": "PASS",
                "provenance_type": "NATIVE",
                "checkpoint_file": str(ckpt_file.relative_to(self.run_dir)),
                "completed_at_utc": record["completed_at_utc"],
                "elapsed_seconds": elapsed,
            }
            state["status"] = "RUNNING"
            atomic_write_json(self.state_path, state)

            with self.metrics_log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "key": key,
                            "elapsed_seconds": elapsed,
                            "resources_before": res_before,
                            "resources_after": res_after,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return record

    def finalize_aggregate_export(
        self,
        summary: dict,
        required_steps: tuple[str, ...] | None = None,
        scientific_status: str = STATUS_COMPLETED,
        status_details: dict | None = None,
    ) -> Path:
        """Verify required steps, granular scientific status, & privacy firewall before export (M04-14, M04D-04)."""
        if scientific_status not in VALID_SCIENTIFIC_STATUSES:
            raise ValueError(f"Invalid scientific_status '{scientific_status}'. Must be in {sorted(VALID_SCIENTIFIC_STATUSES)}.")

        res_final = self.enforce_memory_limit(stage_label="finalize")
        state = json.loads(self.state_path.read_text())
        req = required_steps if required_steps is not None else self.config.required_steps
        completed_keys = set(state["completed_steps"].keys())
        missing = [r for r in req if r not in completed_keys or state["completed_steps"][r].get("status") != "PASS"]
        if missing:
            raise RuntimeError(f"Cannot finalize run: mandatory steps missing or incomplete: {missing[:10]} (total missing={len(missing)})")

        violations = scan_export_payload_for_privacy(summary, path_prefix="aggregate_summary")
        if violations:
            raise PrivacyViolationError(f"Privacy firewall blocked aggregate export: {violations[:5]}")

        # M04D-04: NEVER report overall PASS unless scientific_status == COMPLETED!
        if scientific_status == STATUS_COMPLETED:
            overall_status = "PASS"
        elif scientific_status == STATUS_PARTIALLY_COMPLETED:
            overall_status = STATUS_PARTIALLY_COMPLETED
        elif scientific_status in (STATUS_SCIENTIFIC_FAILURE, STATUS_TECHNICAL_FAILURE):
            overall_status = "FAIL"
        else:
            overall_status = scientific_status

        migrated_steps = sorted(
            k for k, v in state["completed_steps"].items() if v.get("provenance_type") == "MIGRATED_FROM_M04E_VERIFIED"
        )
        native_steps = sorted(
            k for k, v in state["completed_steps"].items() if v.get("provenance_type", "NATIVE") != "MIGRATED_FROM_M04E_VERIFIED"
        )

        export = {
            "run_id": self.config.run_id,
            "stage": self.config.stage,
            "mode": self.config.mode,
            "config_sha256": self.config.config_sha256(),
            "pipeline_version": self.config.pipeline_version,
            "pipeline_code_sha256": self.config.pipeline_code_sha256,
            "search_plan_sha256": self.config.search_plan_sha256,
            "software_versions": collect_software_versions(),
            "status": overall_status,
            "technical_status": "PASS",
            "scientific_status": scientific_status,
            "status_details": status_details or {},
            "required_steps_count": len(req),
            "steps_completed": sorted(completed_keys),
            "checkpoint_provenance_summary": {
                "native_computed_count": len(native_steps),
                "migrated_from_m04e_verified_count": len(migrated_steps),
                "migrated_keys": migrated_steps,
            },
            "memory_warnings": self.memory_warnings,
            "final_resource_snapshot": res_final,
            "privacy_firewall_verified": True,
            "privacy_violations_count": 0,
            "aggregate_summary": summary,
        }
        atomic_write_json(self.aggregate_export_path, export)
        state["status"] = overall_status
        state["scientific_status"] = scientific_status
        state["finalized_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(self.state_path, state)
        return self.aggregate_export_path
