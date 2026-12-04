"""Shared constants, strict read-only cache reader, isolated resumable orchestration, and privacy firewall (Mission 07-C)."""
from __future__ import annotations

from dataclasses import asdict
import csv
import fcntl
import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from digital_4739767_m4 import __version__ as M06_PACKAGE_VERSION
from digital_4739767_m4.cohorts import P3CohortDefinition, build_p3_cohort
from digital_4739767_m4.constants import (
    CANONICAL_PRODUCT_IDS,
    COHORT_SEED,
    FIT_SEEDS,
    FORBIDDEN_EXPORT_KEYS,
    OUTER_HORIZON_MONTHS,
    OUTER_ORIGINS_PREREGISTERED,
    STATISTICS_SEED,
    VALIDATION_ORIGIN_PREREGISTERED,
    PrivacyViolationError,
)
from digital_4739767_m4.orchestrator import (
    SECRET_REGEXES,
    atomic_write_json,
    collect_resource_snapshot,
    compute_pipeline_code_sha256,
    scan_export_payload_for_privacy,
    sha256_bytes,
    sha256_file,
)
from digital_4739767_m4.persistent_cache import (
    CACHE_SCHEMA_VERSION,
    PersistentScientificCache,
    canonical_cache_key,
    sha256_file_stream,
)
from digital_4739767_m4.pipeline_runner import parse_date_to_int
from digital_4739767_m4.telemetry import ProgressTelemetryTracker
from digital_4739767_m4.temporal_panel import (
    STRICT_PRIMARY_POLICY,
    AsOfBundle,
    HorizonOutcomes,
    TransitionPolicy,
    build_as_of_bundle,
    extract_horizon_outcomes,
    sha256_dataframe_exact,
)

from . import __version__ as M07C_VERSION

EXPECTED_M06_VERSION = "0.6.1-opt-b"
EXPECTED_M06_RUN_ID = "digital4739767_m06_primary_opt_b"
EXPECTED_M06_CODE_SHA256 = "7150fae9318c1de83d21318ff197ee3d30afb6c8f0c7a641ef0b6f4115c51eb6"
EXPECTED_M06_AGGREGATE_SHA256 = "8c5fad5d26567db9b4fa5abe6d35a7071c32a3e7442e89d6efd6ef122a08a7f1"

EXPECTED_M06_CHECKPOINT_COUNT = 462
EXPECTED_M06_NPY_COUNT = 225
EXPECTED_M06_OUTER_NPY_COUNT = 72
EXPECTED_M06_ABLATION_NPY_COUNT = 144
EXPECTED_M06_HPRR_SCORE_NPY_COUNT = 9

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

FORBIDDEN_EXPORT_CSV_COLUMNS: frozenset[str] = frozenset(
    {
        "customer_id",
        "customer_ids",
        "ncodpers",
        "user_idx",
        "user_indices",
        "user_ids",
        "recommended_items",
        "relevant_items",
        "per_user_scores",
        "per_user_metrics",
        "per_user_lists",
        "individual_labels",
        "individual_profiles",
        "sampled_pairs",
        "user_factors",
        "row_id",
    }
)

FORBIDDEN_EXPORT_SUFFIXES: tuple[str, ...] = (
    ".npy",
    ".npz",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".parquet",
    ".feather",
    ".tar.gz",
    ".h5",
    ".hdf5",
    ".joblib",
)

FORBIDDEN_EXPORT_PATH_TOKENS: tuple[str, ...] = (
    ".working_arrays",
    "private_scientific_cache",
    ".private_scientific_cache",
    "private_data",
    "ENSET_PRIVATE_DATA",
    "PRIVATE_SCIENTIFIC_CACHE_DO_NOT_EXPORT",
)


class AlignmentVerificationError(RuntimeError):
    """Raised whenever cohort, customer-order, cutoff, or matrix alignment cannot be proven."""


class StageInterruptedForResumeTest(RuntimeError):
    """Controlled interruption raised only when interrupt_after_steps is explicitly requested."""


def assert_disjoint_path(target_path: Path, protected_paths: list[Path | None], label: str = "output") -> None:
    """Refuse any write path inside or equal to a protected read-only ENSET directory."""
    target = Path(target_path).resolve()
    for raw_prot in protected_paths:
        if raw_prot is None:
            continue
        prot = Path(raw_prot).resolve()
        if target == prot or prot in target.parents or target in prot.parents:
            raise PermissionError(
                f"Refusing {label} path '{target}' because it overlaps protected read-only path '{prot}'."
            )


def atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays cleanly to finite JSON types without fabricating values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


class ReadOnlyCacheReader:
    """Strictly read-only inspector and loader for Mission 06-OPT-B PersistentScientificCache.

    Unlike `PersistentScientificCache.get_pickle()` / `get_arrays()`, this reader NEVER
    acquires write locks, NEVER updates `last_accessed_epoch` inside `.meta.json`,
    NEVER writes quarantine files, and NEVER mutates any file or mtime under `cache_dir`.
    """

    def __init__(
        self,
        cache_dir: Path | None,
        *,
        code_signature: str = EXPECTED_M06_CODE_SHA256,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        self.code_signature = str(code_signature)
        self.hits: int = 0
        self.misses: int = 0
        self.integrity_failures: list[dict[str, Any]] = []

    @property
    def available(self) -> bool:
        return self.cache_dir is not None and self.cache_dir.is_dir()

    def make_key(self, namespace: str, key_fields: dict[str, Any]) -> str:
        enriched = dict(key_fields)
        enriched["_code_signature"] = self.code_signature
        return canonical_cache_key(namespace, enriched)

    def _entry_paths(self, namespace: str, key: str, ext: str) -> tuple[Path, Path]:
        if self.cache_dir is None:
            raise FileNotFoundError("ReadOnlyCacheReader has no cache_dir configured.")
        if namespace not in PersistentScientificCache.ALLOWED_NAMESPACES:
            raise ValueError(f"Unsupported cache namespace: {namespace}")
        ns_dir = self.cache_dir / namespace / key[:2]
        return ns_dir / f"{key}.{ext}", ns_dir / f"{key}.meta.json"

    def has_valid_entry(self, namespace: str, key: str, ext: str) -> tuple[bool, dict[str, Any] | None]:
        if not self.available:
            return False, None
        payload_p, meta_p = self._entry_paths(namespace, key, ext)
        if not payload_p.is_file() or not meta_p.is_file():
            return False, None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("schema_version") != CACHE_SCHEMA_VERSION or meta.get("key") != key:
                self.integrity_failures.append(
                    {"namespace": namespace, "key": key, "reason": "schema_or_key_mismatch"}
                )
                return False, None
            actual_sha = sha256_file_stream(payload_p)
            if actual_sha != str(meta.get("payload_sha256", "")):
                self.integrity_failures.append(
                    {"namespace": namespace, "key": key, "reason": "sha256_mismatch"}
                )
                return False, None
            return True, meta
        except Exception as exc:
            self.integrity_failures.append(
                {"namespace": namespace, "key": key, "reason": f"{type(exc).__name__}:{exc}"}
            )
            return False, None

    def get_pickle(self, namespace: str, key: str) -> tuple[bool, Any]:
        ok, _ = self.has_valid_entry(namespace, key, "pkl")
        if not ok:
            self.misses += 1
            return False, None
        payload_p, _ = self._entry_paths(namespace, key, "pkl")
        try:
            obj = pickle.loads(payload_p.read_bytes())
            self.hits += 1
            return True, obj
        except Exception as exc:
            self.integrity_failures.append(
                {"namespace": namespace, "key": key, "reason": f"pickle_load_error:{type(exc).__name__}:{exc}"}
            )
            self.misses += 1
            return False, None

    def get_arrays(self, namespace: str, key: str) -> tuple[bool, dict[str, np.ndarray] | None]:
        ok, _ = self.has_valid_entry(namespace, key, "npz")
        if not ok:
            self.misses += 1
            return False, None
        payload_p, _ = self._entry_paths(namespace, key, "npz")
        try:
            with np.load(payload_p, allow_pickle=False) as npz:
                out = {name: np.array(npz[name], copy=True) for name in npz.files}
            self.hits += 1
            return True, out
        except Exception as exc:
            self.integrity_failures.append(
                {"namespace": namespace, "key": key, "reason": f"npz_load_error:{type(exc).__name__}:{exc}"}
            )
            self.misses += 1
            return False, None

    def inspect_namespaces(self, verify_hashes: bool = False) -> dict[str, Any]:
        """Return strictly aggregate, non-sensitive inventory of all namespaces in cache_dir."""
        if not self.available or self.cache_dir is None:
            return {
                "cache_available": False,
                "namespaces": {},
                "total_entries": 0,
                "total_size_bytes": 0,
                "total_size_gib": 0.0,
            }
        ns_summary: dict[str, Any] = {}
        total_entries = 0
        total_bytes = 0
        for ns in PersistentScientificCache.ALLOWED_NAMESPACES:
            ns_dir = self.cache_dir / ns
            if not ns_dir.is_dir():
                ns_summary[ns] = {"entries": 0, "size_bytes": 0, "valid_hashes": 0, "corrupt_hashes": 0, "provenances": []}
                continue
            entries = 0
            ns_bytes = 0
            valid_h = 0
            corrupt_h = 0
            provs: list[dict[str, Any]] = []
            for meta_p in sorted(ns_dir.rglob("*.meta.json")):
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    payload_p = meta_p.parent / meta["payload_filename"]
                    if not payload_p.is_file():
                        corrupt_h += 1
                        continue
                    sz = payload_p.stat().st_size + meta_p.stat().st_size
                    entries += 1
                    ns_bytes += sz
                    if verify_hashes:
                        if sha256_file_stream(payload_p) == str(meta.get("payload_sha256", "")):
                            valid_h += 1
                        else:
                            corrupt_h += 1
                    prov = meta.get("provenance", {})
                    if isinstance(prov, dict):
                        safe_prov = {
                            k: v
                            for k, v in prov.items()
                            if str(k).lower() not in FORBIDDEN_EXPORT_KEYS
                        }
                        safe_prov["size_bytes"] = int(payload_p.stat().st_size)
                        safe_prov["key_prefix"] = str(meta.get("key", ""))[:12]
                        provs.append(safe_prov)
                except Exception:
                    corrupt_h += 1
            ns_summary[ns] = {
                "entries": entries,
                "size_bytes": ns_bytes,
                "size_mib": round(ns_bytes / (1024 ** 2), 3),
                "valid_hashes": valid_h if verify_hashes else None,
                "corrupt_hashes": corrupt_h,
                "provenance_samples": provs[:50],
            }
            total_entries += entries
            total_bytes += ns_bytes
        return {
            "cache_available": True,
            "schema_version": CACHE_SCHEMA_VERSION,
            "code_signature_expected": self.code_signature,
            "namespaces": ns_summary,
            "total_entries": total_entries,
            "total_size_bytes": total_bytes,
            "total_size_gib": round(total_bytes / (1024 ** 3), 4),
            "integrity_failures_recorded": len(self.integrity_failures),
        }


class PrimaryRunContext:
    """Read-only loader for a completed Mission 06-OPT-B run directory and its authorized panel/cache."""

    def __init__(
        self,
        primary_run_dir: Path,
        *,
        panel_df: pd.DataFrame | None = None,
        products_df: pd.DataFrame | None = None,
        product_ids: tuple[str, ...] | None = None,
        primary_cache_dir: Path | None = None,
        search_plan: dict[str, Any] | None = None,
    ) -> None:
        self.primary_run_dir = Path(primary_run_dir).resolve()
        if not self.primary_run_dir.is_dir():
            raise FileNotFoundError(f"Primary run directory not found: {self.primary_run_dir}")

        self.run_config_path = self.primary_run_dir / "run_config.immutable.json"
        self.state_path = self.primary_run_dir / "checkpoint_state.json"
        self.aggregate_path = self.primary_run_dir / "aggregate_outputs.json"
        self.checkpoints_dir = self.primary_run_dir / "checkpoints"
        self.working_arrays_dir = self.primary_run_dir / ".working_arrays"

        self.run_config: dict[str, Any] = json.loads(self.run_config_path.read_text(encoding="utf-8"))
        self.checkpoint_state: dict[str, Any] = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.aggregate_export: dict[str, Any] = json.loads(self.aggregate_path.read_text(encoding="utf-8"))
        self.aggregate_sha256: str = sha256_file(self.aggregate_path)
        self.pipeline_code_sha256: str = str(self.run_config.get("pipeline_code_sha256", ""))
        self.pipeline_version: str = str(self.run_config.get("pipeline_version", ""))
        self.search_plan = search_plan

        self.panel_df = panel_df
        self.products_df = products_df
        self.product_ids: tuple[str, ...] = (
            tuple(product_ids)
            if product_ids is not None
            else (
                tuple(products_df["product_id"].astype(str).tolist())
                if products_df is not None
                else CANONICAL_PRODUCT_IDS
            )
        )

        rt_fp = self.run_config.get("runtime_fingerprint", {})
        tp_dict = rt_fp.get("transition_policy", {})
        self.policy = (
            TransitionPolicy(**tp_dict) if tp_dict else STRICT_PRIMARY_POLICY
        )
        rt_hw = rt_fp.get("runtime_hardware", {})
        self.p3_max_users: int | None = rt_hw.get("p3_max_users", 10000)
        seeds_blk = rt_fp.get("seeds", {})
        self.cohort_seed: int = int(seeds_blk.get("cohort_seed", COHORT_SEED))
        self.fit_seeds: list[int] = [int(s) for s in seeds_blk.get("fit_seeds", list(FIT_SEEDS))]
        self.statistics_seed: int = int(seeds_blk.get("statistics_seed", STATISTICS_SEED))
        self.bootstrap_replications: int = int(rt_hw.get("bootstrap_replications", 1000))
        self.permutation_replications: int = int(rt_hw.get("permutation_replications", 10000))
        self.tie_break_policy: str = str(rt_hw.get("tie_break_policy", "deterministic_proposed_v2"))

        temp_blk = rt_fp.get("temporal", {})
        self.validation_origin: int = parse_date_to_int(
            temp_blk.get("selection_origin", VALIDATION_ORIGIN_PREREGISTERED)
        )
        self.outer_origins: list[int] = [
            parse_date_to_int(x) for x in temp_blk.get("outer_cutoffs", list(OUTER_ORIGINS_PREREGISTERED))
        ]
        self.horizon_months: int = int(temp_blk.get("outer_horizon_months", OUTER_HORIZON_MONTHS))
        self.families: tuple[str, ...] = tuple(rt_fp.get("families", []))

        self.cache_reader = ReadOnlyCacheReader(
            primary_cache_dir,
            code_signature=self.pipeline_code_sha256 or compute_pipeline_code_sha256(),
        )
        self._panel_digest_cache: str | None = None
        self._bundles: dict[int, AsOfBundle] = {}
        self._outcomes: dict[int, HorizonOutcomes] = {}
        self._cohorts: dict[int, P3CohortDefinition] = {}
        self._checkpoints_cache: dict[str, dict[str, Any]] | None = None

    def compute_panel_digest(self) -> str | None:
        if self._panel_digest_cache is not None:
            return self._panel_digest_cache
        exp_hashes = self.run_config.get("expected_input_hashes") or {}
        if exp_hashes and self.panel_df is not None:
            self._panel_digest_cache = sha256_bytes(
                json.dumps(
                    {
                        "expected_input_hashes": exp_hashes,
                        "product_ids": list(self.product_ids),
                        "n_rows": int(len(self.panel_df)),
                        "n_cols": int(self.panel_df.shape[1]),
                        "pipeline_code_sha256": str(self.pipeline_code_sha256),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            )
            return self._panel_digest_cache
        if self.panel_df is not None:
            self._panel_digest_cache = sha256_bytes(
                json.dumps(
                    {
                        "panel_exact_sha256": sha256_dataframe_exact(self.panel_df),
                        "product_ids": list(self.product_ids),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            return self._panel_digest_cache
        return None

    def load_all_checkpoints(self) -> dict[str, dict[str, Any]]:
        if self._checkpoints_cache is None:
            loaded: dict[str, dict[str, Any]] = {}
            for p in sorted(self.checkpoints_dir.glob("*.json")):
                loaded[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            self._checkpoints_cache = loaded
        return self._checkpoints_cache

    def load_working_array(self, key: str, expected_sha256: str) -> np.ndarray:
        path = self.working_arrays_dir / f"{key}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing working array: {path}")
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise AlignmentVerificationError(
                f"SHA-256 mismatch for working array '{key}': expected {expected_sha256}, got {actual}"
            )
        arr = np.load(path, allow_pickle=False)
        if arr.dtype != np.float64:
            raise AlignmentVerificationError(f"Unexpected dtype for '{key}': expected float64, got {arr.dtype}")
        if not np.isfinite(arr).all():
            raise AlignmentVerificationError(f"Non-finite values detected in working array '{key}'.")
        return arr

    def get_bundle(self, origin: int) -> AsOfBundle:
        o = int(origin)
        if o in self._bundles:
            return self._bundles[o]
        panel_digest = self.compute_panel_digest()
        if self.cache_reader.available and panel_digest is not None:
            disk_key = self.cache_reader.make_key(
                "bundles",
                {
                    "panel_digest": panel_digest,
                    "origin_date": o,
                    "product_ids": list(self.product_ids),
                    "policy": asdict(self.policy),
                    "code_version": self.pipeline_version or M06_PACKAGE_VERSION,
                },
            )
            hit, loaded = self.cache_reader.get_pickle("bundles", disk_key)
            if hit and loaded is not None:
                self._bundles[o] = loaded
                return loaded
        if self.panel_df is None:
            raise RuntimeError(
                f"Cannot load AsOfBundle for origin {o}: cache miss and panel_df not provided."
            )
        b = build_as_of_bundle(self.panel_df, o, self.product_ids, policy=self.policy)
        if panel_digest is not None:
            b.provenance["source_data_digest"] = panel_digest
            b._content_fingerprints_cache = None
            _ = b.content_fingerprints()
        self._bundles[o] = b
        return b

    def get_outcomes(self, origin: int, horizon_months: int | None = None) -> HorizonOutcomes:
        o = int(origin)
        h = int(horizon_months if horizon_months is not None else self.horizon_months)
        if o in self._outcomes and self._outcomes[o].horizon_months == h:
            return self._outcomes[o]
        b = self.get_bundle(o)
        panel_digest = self.compute_panel_digest()
        if self.cache_reader.available and panel_digest is not None:
            fps = b.content_fingerprints()
            disk_key = self.cache_reader.make_key(
                "outcomes",
                {
                    "panel_digest": panel_digest,
                    "origin_date": o,
                    "horizon_months": h,
                    "bundle_content_sha256": fps["bundle_content_sha256"],
                    "product_ids": list(self.product_ids),
                    "policy": asdict(self.policy),
                    "code_version": self.pipeline_version or M06_PACKAGE_VERSION,
                },
            )
            hit, loaded = self.cache_reader.get_pickle("outcomes", disk_key)
            if hit and loaded is not None:
                self._outcomes[o] = loaded
                return loaded
        if self.panel_df is None:
            raise RuntimeError(
                f"Cannot load HorizonOutcomes for origin {o}: cache miss and panel_df not provided."
            )
        out = extract_horizon_outcomes(self.panel_df, b, horizon_months=h, policy=self.policy)
        self._outcomes[o] = out
        return out

    def get_cohort(self, origin: int) -> P3CohortDefinition:
        o = int(origin)
        if o in self._cohorts:
            return self._cohorts[o]
        b = self.get_bundle(o)
        coh = build_p3_cohort(
            b,
            max_users=self.p3_max_users,
            cohort_seed=self.cohort_seed,
            require_exact_snapshot=True,
            require_all_24_known=True,
        )
        self._cohorts[o] = coh
        return coh

    def get_expected_cohort_sha256(self, origin: int) -> str | None:
        o_str = str(int(origin))
        diag = self.aggregate_export.get("aggregate_summary", {}).get("cohort_and_censoring", {})
        if int(origin) == self.validation_origin:
            val_c = diag.get("validation_origin", {}).get("cohort", {})
            if "cohort_sha256" in val_c:
                return str(val_c["cohort_sha256"])
        outer_c = diag.get("outer_origins", {}).get(o_str, {}).get("cohort", {})
        if "cohort_sha256" in outer_c:
            return str(outer_c["cohort_sha256"])
        return None


class Mission07CStageManager:
    """Isolated resumable checkpoint manager for Mission 07-C outputs under $BASE/mission_07_c_runs/."""

    def __init__(
        self,
        output_dir: Path,
        *,
        stage_name: str,
        protected_paths: list[Path | None] | None = None,
        run_fingerprint: dict[str, Any] | None = None,
        min_free_disk_gib: float = 1.0,
        interrupt_after_steps: int | None = None,
        emit_terminal_progress: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        assert_disjoint_path(self.output_dir, protected_paths or [], label=f"stage:{stage_name}")
        self.stage_name = str(stage_name)
        self.min_free_disk_gib = float(min_free_disk_gib)
        self.interrupt_after_steps = interrupt_after_steps
        self._fresh_steps = 0

        self.checkpoints_dir = self.output_dir / ".m07c_checkpoints"
        self.state_path = self.output_dir / ".m07c_state.json"
        self.lock_path = self.output_dir / ".m07c.lock"
        self.telemetry = ProgressTelemetryTracker(
            self.output_dir / "progress_telemetry.jsonl",
            emit_terminal=emit_terminal_progress,
        )
        fp_payload = {
            "m07c_version": M07C_VERSION,
            "stage_name": self.stage_name,
            "fingerprint": json_safe(run_fingerprint or {}),
        }
        self.fingerprint_sha256 = sha256_bytes(
            json.dumps(fp_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        )
        self._lock_fh = None

    def __enter__(self) -> "Mission07CStageManager":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(f"Output directory '{self.output_dir}' is already locked by another process.") from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "stage": self.stage_name}) + "\n")
        fh.flush()
        self._lock_fh = fh

        snap = collect_resource_snapshot(self.output_dir)
        if snap["disk_free_gib"] < self.min_free_disk_gib:
            raise RuntimeError(
                f"Insufficient disk space at {self.output_dir}: {snap['disk_free_gib']} GiB < {self.min_free_disk_gib} GiB."
            )

        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("fingerprint_sha256") != self.fingerprint_sha256:
                raise RuntimeError(
                    f"Mission 07-C stage fingerprint mismatch in '{self.output_dir}'; refusing checkpoint reuse."
                )
            state["resume_count"] = int(state.get("resume_count", 0)) + 1
            state["last_resumed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            atomic_write_json(self.state_path, state)
        else:
            atomic_write_json(
                self.state_path,
                {
                    "stage_name": self.stage_name,
                    "m07c_version": M07C_VERSION,
                    "fingerprint_sha256": self.fingerprint_sha256,
                    "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "resume_count": 0,
                    "completed_steps": {},
                },
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_fh.close()
                self._lock_fh = None

    def is_step_done(self, step_id: str, required_files: list[Path] | None = None) -> tuple[bool, dict[str, Any] | None]:
        ckpt_p = self.checkpoints_dir / f"{step_id}.json"
        if not ckpt_p.is_file():
            return False, None
        rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
        if rec.get("fingerprint_sha256") != self.fingerprint_sha256 or rec.get("status") != "PASS":
            return False, None
        for rel_path, expected_sha in (rec.get("output_file_sha256") or {}).items():
            full_p = self.output_dir / rel_path
            if not full_p.is_file() or sha256_file(full_p) != expected_sha:
                return False, None
        for rf in required_files or []:
            if not Path(rf).is_file():
                return False, None
        return True, rec

    def run_step(
        self,
        step_id: str,
        fn: Callable[[], dict[str, Any]],
        *,
        expected_outputs: list[Path] | None = None,
    ) -> dict[str, Any]:
        done, saved = self.is_step_done(step_id, required_files=expected_outputs)
        if done and saved is not None:
            return saved["result"]

        if self.interrupt_after_steps is not None and self._fresh_steps >= int(self.interrupt_after_steps):
            raise StageInterruptedForResumeTest(
                f"Controlled interruption in '{self.stage_name}' after {self._fresh_steps} fresh steps (before {step_id})."
            )

        t0 = time.perf_counter()
        result = json_safe(fn())
        elapsed = round(time.perf_counter() - t0, 4)

        violations = scan_export_payload_for_privacy(result, path_prefix=f"m07c.{step_id}")
        if violations:
            raise PrivacyViolationError(f"Privacy firewall blocked checkpoint '{step_id}': {violations[:5]}")

        out_hashes: dict[str, str] = {}
        for p in expected_outputs or []:
            rp = Path(p).resolve()
            if rp.is_file():
                rel = rp.relative_to(self.output_dir).as_posix()
                out_hashes[rel] = sha256_file(rp)

        rec = {
            "step_id": step_id,
            "stage_name": self.stage_name,
            "status": "PASS",
            "fingerprint_sha256": self.fingerprint_sha256,
            "elapsed_seconds": elapsed,
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "output_file_sha256": out_hashes,
            "result": result,
        }
        atomic_write_json(self.checkpoints_dir / f"{step_id}.json", rec)
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state["completed_steps"][step_id] = {
            "status": "PASS",
            "elapsed_seconds": elapsed,
            "completed_at_utc": rec["completed_at_utc"],
            "output_file_sha256": out_hashes,
        }
        atomic_write_json(self.state_path, state)
        self.telemetry.emit(substep=step_id, elapsed_seconds=elapsed)
        self._fresh_steps += 1
        return result


def scan_csv_for_privacy(csv_path: Path) -> list[dict[str, Any]]:
    """Inspect a CSV export file for forbidden individual columns, secret tokens, or raw customer ID patterns."""
    violations: list[dict[str, Any]] = []
    rel = str(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        lower_cols = {c.strip().lower(): c for c in header}
        for bad_col in sorted(FORBIDDEN_EXPORT_CSV_COLUMNS & set(lower_cols.keys())):
            violations.append({"file": rel, "reason": f"forbidden_individual_csv_column:{lower_cols[bad_col]}"})
        for row_idx, row in enumerate(reader, start=2):
            joined = ",".join(row)
            for rx in SECRET_REGEXES:
                if rx.search(joined):
                    violations.append({"file": rel, "line": row_idx, "reason": "secret_token_pattern"})
                    break
            if len(violations) >= 25:
                break
    return violations


def scan_json_for_privacy(json_path: Path) -> list[dict[str, Any]]:
    """Inspect a JSON export file using the Mission 04E/07-C recursive privacy firewall."""
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [{"file": str(json_path), "reason": f"invalid_json:{type(exc).__name__}:{exc}"}]
    raw_v = scan_export_payload_for_privacy(payload, path_prefix=json_path.name)
    return [{"file": str(json_path), **v} for v in raw_v]


def audit_export_directory(export_dir: Path) -> dict[str, Any]:
    """Audit every file inside an export staging directory before transfer outside ENSET (Section 19)."""
    root = Path(export_dir).resolve()
    violations: list[dict[str, Any]] = []
    checked_files: list[dict[str, Any]] = []

    if not root.is_dir():
        raise FileNotFoundError(f"Export directory not found: {root}")

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(tok in rel for tok in FORBIDDEN_EXPORT_PATH_TOKENS):
            violations.append({"file": rel, "reason": "forbidden_private_path_token"})
            continue
        if any(p.name.lower().endswith(suf) for suf in FORBIDDEN_EXPORT_SUFFIXES):
            violations.append({"file": rel, "reason": f"forbidden_binary_or_private_suffix:{p.suffix}"})
            continue
        if p.suffix.lower() == ".csv":
            violations.extend(scan_csv_for_privacy(p))
        elif p.suffix.lower() == ".json":
            violations.extend(scan_json_for_privacy(p))
        elif p.suffix.lower() in (".md", ".txt", ".yaml", ".yml", ".py", ".sh"):
            text = p.read_text(encoding="utf-8", errors="replace")
            for rx in SECRET_REGEXES:
                if rx.search(text):
                    violations.append({"file": rel, "reason": "secret_token_pattern"})
                    break
        checked_files.append(
            {
                "path": rel,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        )

    return {
        "status": "PASS" if not violations else "FAIL",
        "audited_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files_checked": len(checked_files),
        "violations_count": len(violations),
        "violations": violations[:50],
        "files": checked_files,
        "individual_data_present": bool(violations),
        "manual_review_required_before_external_transfer": True,
    }
