"""Shared constants, authorization gate, read-only B01 loader, and isolated resumable stage manager (Mission 08-A)."""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from digital_4739767_m4.constants import PrivacyViolationError
from digital_4739767_m4.orchestrator import (
    atomic_write_json,
    collect_resource_snapshot,
    scan_export_payload_for_privacy,
    sha256_bytes,
    sha256_file,
)
from digital_4739767_m4.telemetry import ProgressTelemetryTracker
from digital_4739767_m7c.common import (
    EXPECTED_M06_CODE_SHA256,
    FORBIDDEN_EXPORT_CSV_COLUMNS,
    FORBIDDEN_EXPORT_PATH_TOKENS,
    FORBIDDEN_EXPORT_SUFFIXES,
    HEX64_RE,
    AlignmentVerificationError,
    PrimaryRunContext,
    StageInterruptedForResumeTest,
    assert_disjoint_path,
    atomic_write_csv,
    atomic_write_text,
    audit_export_directory,
    json_safe,
)

from . import __version__ as M08A_VERSION

OWNERSHIP_GBDT_14_CONFIG: dict[str, Any] = {
    "configuration_id": "ownership_gbdt_14",
    "implementation": "sklearn.ensemble.HistGradientBoostingClassifier",
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "min_samples_leaf": 50,
    "parameter_complexity": 9300,
}

MAX_B01_REFITS: int = 9
K5_CONSISTENCY_TOL: float = 1e-12
SCALAR_ORACLE_TOL: float = 1e-12

NINE_MODEL_FAMILIES: tuple[str, ...] = (
    "global_popularity",
    "segment_popularity",
    "item_cf",
    "cluster_item_cf",
    "implicit_als",
    "gradient_boosting",
    "sequential_gru",
    "hprr",
    "ownership_history_gbdt",
)

M08A_FORBIDDEN_EXPORT_TOKENS: tuple[str, ...] = (
    *FORBIDDEN_EXPORT_PATH_TOKENS,
    "private_scores_do_not_export",
    "PRIVATE_SCORES_DO_NOT_EXPORT",
    ".working_arrays_b01",
    ".m08a_checkpoints",
    ".m07c_checkpoints",
)


class K5ConsistencyGateError(RuntimeError):
    """Raised immediately (fail-fast) whenever regenerated scores violate the B01 K=5 consistency gate (> 1e-12)."""


def verify_ownership_gbdt_14_config(cfg: dict[str, Any]) -> None:
    """Ensure strictly that ONLY the frozen winning configuration ownership_gbdt_14 is used (no hyperparameter search)."""
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a dictionary.")
    checks = [
        ("configuration_id", "ownership_gbdt_14"),
        ("max_iter", 300),
        ("learning_rate", 0.05),
        ("max_leaf_nodes", 31),
        ("l2_regularization", 1.0),
        ("min_samples_leaf", 50),
    ]
    mismatches = []
    for k, expected in checks:
        actual = cfg.get(k)
        if isinstance(expected, float):
            if actual is None or abs(float(actual) - expected) > 1e-12:
                mismatches.append(f"{k}={actual!r} (expected {expected!r})")
        else:
            if actual != expected:
                mismatches.append(f"{k}={actual!r} (expected {expected!r})")
    if mismatches:
        raise ValueError(
            "Mission 08-A forbids hyperparameter changes; configuration does not match frozen ownership_gbdt_14: "
            + ", ".join(mismatches)
        )


def build_m08a_authorization_template(
    *,
    inventory_report_sha256: str,
    refits_needed: int = MAX_B01_REFITS,
) -> dict[str, Any]:
    """Generate a human-fillable JSON receipt authorizing strictly <=9 refits of ownership_gbdt_14."""
    return {
        "authorization_type": "mission_08_a_b01_targeted_refit",
        "mission_id": "08-A",
        "approved": False,
        "approver_name": "<SCIENTIFIC_LEAD_NAME>",
        "approved_at_utc": "<YYYY-MM-DDTHH:MM:SSZ>",
        "authorized_configuration_id": "ownership_gbdt_14",
        "max_allowed_fits": int(min(MAX_B01_REFITS, max(0, refits_needed))),
        "inventory_report_status": "PASS",
        "inventory_report_sha256": str(inventory_report_sha256),
        "isolated_output_policy_acknowledged": True,
        "no_overwrite_of_prior_missions_acknowledged": True,
        "notes": (
            "Set approved=true and fill approver_name and approved_at_utc after reviewing M08A_INVENTORY_REPORT.json. "
            "Authorizes at most 9 refits of ownership_gbdt_14 (3 outer cutoffs x 3 seeds) with mandatory K=5 gate <= 1e-12."
        ),
    }


def validate_m08a_refit_authorization(
    *,
    unlock_flag: bool,
    authorization_path: Path | None,
    output_dir: Path,
    private_scores_dir: Path,
    protected_paths: list[Path | None],
    inventory_report_path: Path | None = None,
    requested_max_fits: int = MAX_B01_REFITS,
) -> dict[str, Any]:
    """Fail-closed human authorization gate required before ANY real Santander refit in Mission 08-A."""
    assert_disjoint_path(output_dir, protected_paths, label="m08a_output_dir")
    assert_disjoint_path(private_scores_dir, protected_paths, label="m08a_private_scores_dir")

    if int(requested_max_fits) > MAX_B01_REFITS or int(requested_max_fits) < 1:
        raise ValueError(f"Mission 08-A refit cap must be within [1, {MAX_B01_REFITS}], got {requested_max_fits}.")

    if not unlock_flag:
        raise PermissionError(
            "Mission 08-A Task A refit is LOCKED by default. Provide --unlock-b01-refit and a signed "
            "--authorization-json receipt after reviewing M08A_INVENTORY_REPORT.json."
        )
    if authorization_path is None:
        raise PermissionError("Mission 08-A Task A refit requires --authorization-json pointing to a signed JSON receipt.")
    apath = Path(authorization_path).resolve()
    if not apath.is_file():
        raise PermissionError(f"Mission 08-A authorization file not found: {apath}")

    try:
        auth = json.loads(apath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PermissionError(f"Unreadable Mission 08-A authorization JSON: {apath}") from exc

    if not isinstance(auth, dict):
        raise PermissionError("Mission 08-A authorization file must contain a JSON object.")

    errors: list[str] = []
    if auth.get("authorization_type") != "mission_08_a_b01_targeted_refit":
        errors.append("authorization_type must be 'mission_08_a_b01_targeted_refit'.")
    if str(auth.get("mission_id", "")) != "08-A":
        errors.append("mission_id must be '08-A'.")
    if auth.get("approved") is not True:
        errors.append("approved must be strictly true.")
    if not str(auth.get("approver_name", "")).strip() or "<" in str(auth.get("approver_name", "")):
        errors.append("approver_name must be filled with a real name.")
    if not str(auth.get("approved_at_utc", "")).strip() or "<" in str(auth.get("approved_at_utc", "")):
        errors.append("approved_at_utc must be filled with an ISO-8601 UTC timestamp.")
    if str(auth.get("authorized_configuration_id", "")) != "ownership_gbdt_14":
        errors.append("authorized_configuration_id must be strictly 'ownership_gbdt_14'.")
    max_auth_fits = auth.get("max_allowed_fits")
    if not isinstance(max_auth_fits, int) or max_auth_fits < 1 or max_auth_fits > MAX_B01_REFITS:
        errors.append(f"max_allowed_fits must be an integer in [1, {MAX_B01_REFITS}].")
    elif int(requested_max_fits) > max_auth_fits:
        errors.append(f"requested_max_fits ({requested_max_fits}) exceeds authorized max_allowed_fits ({max_auth_fits}).")
    if auth.get("inventory_report_status") != "PASS":
        errors.append("inventory_report_status must be 'PASS'.")

    exp_inv_sha = str(auth.get("inventory_report_sha256", ""))
    if not HEX64_RE.match(exp_inv_sha):
        errors.append("inventory_report_sha256 must be a valid 64-hex SHA-256.")
    elif inventory_report_path is not None:
        ipath = Path(inventory_report_path).resolve()
        if not ipath.is_file():
            errors.append(f"Referenced inventory report not found: {ipath}")
        else:
            actual_sha = sha256_file(ipath)
            if actual_sha != exp_inv_sha:
                errors.append(
                    f"inventory_report_sha256 mismatch: receipt has {exp_inv_sha}, actual file has {actual_sha}."
                )
            inv_obj = json.loads(ipath.read_text(encoding="utf-8"))
            if inv_obj.get("status") != "PASS":
                errors.append(f"Referenced inventory report status is {inv_obj.get('status')!r}, not 'PASS'.")

    if auth.get("isolated_output_policy_acknowledged") is not True:
        errors.append("isolated_output_policy_acknowledged must be true.")
    if auth.get("no_overwrite_of_prior_missions_acknowledged") is not True:
        errors.append("no_overwrite_of_prior_missions_acknowledged must be true.")

    if errors:
        raise PermissionError("Mission 08-A refit authorization rejected: " + "; ".join(errors))

    return {
        "status": "AUTHORIZED",
        "mission_id": "08-A",
        "authorized_configuration_id": "ownership_gbdt_14",
        "max_allowed_fits": int(max_auth_fits),
        "approver_name": str(auth["approver_name"]).strip(),
        "approved_at_utc": str(auth["approved_at_utc"]).strip(),
        "inventory_report_sha256": exp_inv_sha,
        "authorization_file_sha256": sha256_file(apath),
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


class B01ArtifactLoader:
    """Strictly read-only verifier and loader for Mission 07-C B01 ownership_history_gbdt outputs."""

    def __init__(
        self,
        b01_run_dir: Path,
        *,
        expected_config_id: str = "ownership_gbdt_14",
        existing_scores_dir: Path | None = None,
    ) -> None:
        self.b01_run_dir = Path(b01_run_dir).resolve()
        self.expected_config_id = str(expected_config_id)
        self.existing_scores_dir = Path(existing_scores_dir).resolve() if existing_scores_dir is not None else None
        if not self.b01_run_dir.is_dir():
            raise FileNotFoundError(f"B01 run directory not found: {self.b01_run_dir}")

        self.summary_path = self.b01_run_dir / "B01_OWNERSHIP_GBDT_SUMMARY.json"
        self.checkpoints_dir = self.b01_run_dir / ".m07c_checkpoints"
        self.working_dir = self.b01_run_dir / ".working_arrays_b01"
        self.state_path = self.b01_run_dir / ".m07c_state.json"

        self.summary: dict[str, Any] = (
            json.loads(self.summary_path.read_text(encoding="utf-8")) if self.summary_path.is_file() else {}
        )
        self.state: dict[str, Any] = (
            json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.is_file() else {}
        )

    def detect_b01_snapshot_cache_mode(self) -> dict[str, Any]:
        """Inspect B01 state and checkpoint timestamps read-only to identify snapshot_cache regime."""
        resume_count = int(self.state.get("resume_count", 0)) if self.state else 0
        has_val_steps = any(
            str(k).startswith("b01_val_") for k in (self.state.get("completed_steps") or {}).keys()
        )
        recommended = "continuous_from_val" if (resume_count == 0 and has_val_steps) else "outer_only"
        return {
            "b01_resume_count": resume_count,
            "b01_has_validation_steps": has_val_steps,
            "recommended_snapshot_cache_mode": recommended,
        }

    def outer_step_id(self, origin: int, seed: int) -> str:
        return f"b01_outer_orig_{int(origin)}_cfg_{self.expected_config_id}_seed_{int(seed)}"

    def load_outer_checkpoint(self, origin: int, seed: int) -> dict[str, Any]:
        step_id = self.outer_step_id(origin, seed)
        ckpt_p = self.checkpoints_dir / f"{step_id}.json"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing B01 outer checkpoint: {ckpt_p}")
        rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
        if rec.get("status") != "PASS":
            raise AlignmentVerificationError(f"B01 checkpoint {step_id} status is {rec.get('status')!r}, not PASS.")
        res = rec.get("result") or {}
        if str(res.get("configuration_id", "")) != self.expected_config_id:
            raise AlignmentVerificationError(
                f"B01 checkpoint {step_id} configuration_id={res.get('configuration_id')!r}, expected {self.expected_config_id!r}."
            )
        if int(res.get("origin_date", -1)) != int(origin) or int(res.get("seed", -1)) != int(seed):
            raise AlignmentVerificationError(f"B01 checkpoint {step_id} origin/seed metadata mismatch.")
        return rec

    def load_verified_k5_per_user_matrix(
        self,
        origin: int,
        seed: int,
        *,
        expected_cohort_sha256: str | None = None,
        expected_n_users: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Load B01 per-user K=5 metric matrix after strict SHA-256, cohort, and shape verification."""
        rec = self.load_outer_checkpoint(origin, seed)
        step_id = self.outer_step_id(origin, seed)
        res = rec["result"]
        if expected_cohort_sha256 is not None and str(res.get("cohort_sha256", "")) != str(expected_cohort_sha256):
            raise AlignmentVerificationError(
                f"B01 cohort_sha256 mismatch for {step_id}: checkpoint={res.get('cohort_sha256')}, expected={expected_cohort_sha256}."
            )

        rel_key = f".working_arrays_b01/{step_id}_pu.npy"
        pu_path = self.working_dir / f"{step_id}_pu.npy"
        if not pu_path.is_file():
            raise FileNotFoundError(f"Missing B01 K=5 per-user NPY matrix: {pu_path}")

        out_hashes = rec.get("output_file_sha256") or {}
        expected_sha = out_hashes.get(rel_key)
        actual_sha = sha256_file(pu_path)
        if expected_sha is not None and actual_sha != str(expected_sha):
            raise AlignmentVerificationError(
                f"SHA-256 mismatch on B01 K=5 matrix {pu_path.name}: expected={expected_sha}, actual={actual_sha}."
            )

        arr = np.load(pu_path, allow_pickle=False)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise AlignmentVerificationError(f"Invalid B01 K=5 matrix shape/finiteness for {step_id}: {arr.shape}")
        if expected_n_users is not None and arr.shape[0] != int(expected_n_users):
            raise AlignmentVerificationError(
                f"B01 K=5 row count mismatch for {step_id}: got {arr.shape[0]}, expected {expected_n_users}."
            )
        return np.asarray(arr, dtype=np.float64), {
            "step_id": step_id,
            "npy_path": str(pu_path),
            "npy_sha256": actual_sha,
            "checkpoint_sha256_verified": expected_sha is not None,
            "cohort_sha256": str(res.get("cohort_sha256", "")),
            "supervised_pair_sha256": str(res.get("supervised_pair_sha256", "")),
            "configuration_id": str(res.get("configuration_id", "")),
            "metrics": res.get("metrics", {}),
        }

    def find_existing_scores_or_state(self, origin: int, seed: int) -> dict[str, Any]:
        """Check read-only if pre-existing full score matrix or fitted model state exists for (origin, seed)."""
        step_id = self.outer_step_id(origin, seed)
        candidate_score_paths = [
            self.working_dir / f"{step_id}_scores.npy",
            self.b01_run_dir / f"{step_id}_scores.npy",
        ]
        if self.existing_scores_dir is not None:
            candidate_score_paths.extend(
                [
                    self.existing_scores_dir / f"b01_{self.expected_config_id}_orig_{int(origin)}_seed_{int(seed)}_scores.npy",
                    self.existing_scores_dir / f"{step_id}_scores.npy",
                ]
            )
        for sp in candidate_score_paths:
            if sp.is_file():
                return {"available": True, "kind": "score_matrix_npy", "path": str(sp)}

        candidate_model_paths = [
            self.working_dir / f"{step_id}_model.pkl",
            self.working_dir / f"{step_id}_model.joblib",
            self.b01_run_dir / f"{step_id}_model.pkl",
        ]
        for mp in candidate_model_paths:
            if mp.is_file():
                return {"available": True, "kind": "fitted_model_artifact", "path": str(mp)}

        return {"available": False, "kind": "none", "path": None}

    def audit_all_outer_artifacts(self, ctx: PrimaryRunContext) -> dict[str, Any]:
        """Verify all 9 B01 outer checkpoints, K=5 matrices, winner config, and score availability."""
        winner_cfg = self.summary.get("winner_config")
        if winner_cfg is not None:
            verify_ownership_gbdt_14_config(winner_cfg)

        entries = []
        existing_scores_count = 0
        for orig in ctx.outer_origins:
            coh = ctx.get_cohort(orig)
            exp_coh_sha = ctx.get_expected_cohort_sha256(orig) or coh.cohort_sha256
            if coh.cohort_sha256 != exp_coh_sha:
                raise AlignmentVerificationError(
                    f"Primary cohort_sha256 mismatch at origin {orig}: actual={coh.cohort_sha256}, expected={exp_coh_sha}."
                )
            for seed in ctx.fit_seeds:
                arr, meta = self.load_verified_k5_per_user_matrix(
                    orig,
                    seed,
                    expected_cohort_sha256=exp_coh_sha,
                    expected_n_users=len(coh.selected_customer_ids),
                )
                found = self.find_existing_scores_or_state(orig, seed)
                if found["available"]:
                    existing_scores_count += 1
                entries.append(
                    {
                        "origin_date": int(orig),
                        "seed": int(seed),
                        "n_users": int(arr.shape[0]),
                        "n_metrics_k5": int(arr.shape[1]),
                        "k5_npy_sha256": meta["npy_sha256"],
                        "checkpoint_sha256_verified": meta["checkpoint_sha256_verified"],
                        "cohort_sha256": meta["cohort_sha256"],
                        "supervised_pair_sha256": meta["supervised_pair_sha256"],
                        "preexisting_score_or_state": found,
                    }
                )

        total_expected = len(ctx.outer_origins) * len(ctx.fit_seeds)
        return json_safe(
            {
                "status": "PASS",
                "b01_summary_present": self.summary_path.is_file(),
                "expected_configuration_id": self.expected_config_id,
                "winner_config_verified": winner_cfg is not None,
                "k5_matrices_verified": len(entries),
                "expected_outer_runs": total_expected,
                "existing_scores_or_states_found": existing_scores_count,
                "refits_needed": total_expected - existing_scores_count,
                "max_allowed_refits": MAX_B01_REFITS,
                "snapshot_cache_detection": self.detect_b01_snapshot_cache_mode(),
                "entries": entries,
            }
        )


class Mission08AStageManager:
    """Isolated resumable checkpoint manager for Mission 08-A under $BASE/mission_08_a_runs/."""

    def __init__(
        self,
        output_dir: Path,
        *,
        stage_name: str,
        protected_paths: list[Path | None] | None = None,
        run_fingerprint: dict[str, Any] | None = None,
        min_free_disk_gib: float = 0.5,
        interrupt_after_steps: int | None = None,
        emit_terminal_progress: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        assert_disjoint_path(self.output_dir, protected_paths or [], label=f"m08a_stage:{stage_name}")
        self.stage_name = str(stage_name)
        self.min_free_disk_gib = float(min_free_disk_gib)
        self.interrupt_after_steps = interrupt_after_steps
        self._fresh_steps = 0

        self.checkpoints_dir = self.output_dir / ".m08a_checkpoints"
        self.state_path = self.output_dir / ".m08a_state.json"
        self.lock_path = self.output_dir / ".m08a.lock"
        self.telemetry = ProgressTelemetryTracker(
            self.output_dir / "progress_telemetry.jsonl",
            emit_terminal=emit_terminal_progress,
        )
        fp_payload = {
            "m08a_version": M08A_VERSION,
            "stage_name": self.stage_name,
            "fingerprint": json_safe(run_fingerprint or {}),
        }
        self.fingerprint_sha256 = sha256_bytes(
            json.dumps(fp_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        )
        self._lock_fh = None

    def __enter__(self) -> "Mission08AStageManager":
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
                    f"Mission 08-A stage fingerprint mismatch in '{self.output_dir}'; refusing checkpoint reuse."
                )
            state["resume_count"] = int(state.get("resume_count", 0)) + 1
            state["last_resumed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            atomic_write_json(self.state_path, state)
        else:
            atomic_write_json(
                self.state_path,
                {
                    "stage_name": self.stage_name,
                    "m08a_version": M08A_VERSION,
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

    def is_step_done(
        self,
        step_id: str,
        required_files: list[Path] | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        ckpt_p = self.checkpoints_dir / f"{step_id}.json"
        if not ckpt_p.is_file():
            return False, None
        rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
        if rec.get("fingerprint_sha256") != self.fingerprint_sha256 or rec.get("status") != "PASS":
            return False, None
        for abs_or_rel, expected_sha in (rec.get("output_file_sha256") or {}).items():
            full_p = Path(abs_or_rel)
            if not full_p.is_absolute():
                full_p = self.output_dir / full_p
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
    ) -> tuple[dict[str, Any], bool]:
        """Run step or reuse verified checkpoint. Returns (result, was_reused)."""
        done, saved = self.is_step_done(step_id, required_files=expected_outputs)
        if done and saved is not None:
            return saved["result"], True

        if self.interrupt_after_steps is not None and self._fresh_steps >= int(self.interrupt_after_steps):
            raise StageInterruptedForResumeTest(
                f"Controlled interruption in '{self.stage_name}' after {self._fresh_steps} fresh steps (before {step_id})."
            )

        t0 = time.perf_counter()
        result = json_safe(fn())
        elapsed = round(time.perf_counter() - t0, 4)

        violations = scan_export_payload_for_privacy(result, path_prefix=f"m08a.{step_id}")
        if violations:
            raise PrivacyViolationError(f"Privacy firewall blocked checkpoint '{step_id}': {violations[:5]}")

        out_hashes: dict[str, str] = {}
        for p in expected_outputs or []:
            rp = Path(p).resolve()
            if rp.is_file():
                try:
                    key_p = rp.relative_to(self.output_dir).as_posix()
                except ValueError:
                    key_p = str(rp)
                out_hashes[key_p] = sha256_file(rp)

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
        return result, False


__all__ = [
    "EXPECTED_M06_CODE_SHA256",
    "FORBIDDEN_EXPORT_CSV_COLUMNS",
    "FORBIDDEN_EXPORT_PATH_TOKENS",
    "FORBIDDEN_EXPORT_SUFFIXES",
    "HEX64_RE",
    "K5_CONSISTENCY_TOL",
    "K5ConsistencyGateError",
    "M08A_FORBIDDEN_EXPORT_TOKENS",
    "M08A_VERSION",
    "MAX_B01_REFITS",
    "NINE_MODEL_FAMILIES",
    "OWNERSHIP_GBDT_14_CONFIG",
    "SCALAR_ORACLE_TOL",
    "AlignmentVerificationError",
    "B01ArtifactLoader",
    "Mission08AStageManager",
    "PrimaryRunContext",
    "StageInterruptedForResumeTest",
    "assert_disjoint_path",
    "atomic_write_csv",
    "atomic_write_text",
    "audit_export_directory",
    "build_m08a_authorization_template",
    "json_safe",
    "validate_m08a_refit_authorization",
    "verify_ownership_gbdt_14_config",
]
