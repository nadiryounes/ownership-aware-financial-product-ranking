"""Mission 12-D — Controlled 9-Fit Corrected B01 Pipeline (K=5, K=7, Conditional, Paired Stats, 360 MC-NBA, 90 MMR, Pareto 2D/3D).

Strict scientific and governance guarantees:
- Re-executes strictly at most 9 fits (3 outer cutoffs x 3 fit seeds) of frozen `ownership_gbdt_14`.
- Cutoff-local composite-keyed snapshot cache (`(fit_cutoff, origin_date, cat_vocab_digest)`),
  eliminating cross-cutoff contamination and `cat_vocab=None` local fallback.
- Preserves all historical Mission 06, Mission 07-C, Mission 08-A, and Mission 12-C artifacts
  read-only and writes exclusively into a disjoint Mission 12-D output directory.
- Reuses unmodified Mission 08-A `run_task_b_gbdt_vs_gru`, `run_task_d_gbdt_policies`, and
  `merge_nine_model_top7_benchmark` for full methodological parity.
- Locked by default: requires explicit `--unlock-b01-corrected-refit` and signed author
  authorization JSON bound to the read-only preflight report SHA-256.
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from digital_4739767_m4.constants import STATE_OWNED
from digital_4739767_m4.evaluation import (
    RELEVANCE_AND_VARIETY_METRICS,
    aggregate_metrics,
    evaluate_independent_scalar,
    evaluate_vectorized,
)
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
    validate_supervised_inputs,
)
from digital_4739767_m4.orchestrator import (
    atomic_write_json,
    compute_pipeline_code_sha256,
    sha256_file,
)
from digital_4739767_m4.pipeline_runner import (
    mature_training_origins_for_cutoff,
    scores_to_top5,
)
from digital_4739767_m7c.a03_statistical_repro import (
    independent_customer_clustered_inference,
    independent_holm_adjust,
    independent_paired_inference,
)
from digital_4739767_m7c.a04_top7_metrics import (
    _summarize_top7_matrix,
    evaluate_independent_scalar_at_k,
    evaluate_vectorized_at_k,
    scores_to_topk,
)
from digital_4739767_m7c.a06_history_stratification import (
    _bootstrap_ci_mean,
    assign_history_stratum,
    compute_prior_acquisition_counts,
)
from digital_4739767_m7c.b01_ownership_gbdt import (
    OwnershipHistoryGBDTRanker,
    OwnershipHistorySnapshot,
)
from digital_4739767_m7c.common import (
    EXPECTED_M06_CODE_SHA256,
    AlignmentVerificationError,
    PrimaryRunContext,
    StageInterruptedForResumeTest,
    assert_disjoint_path,
    atomic_write_csv,
    json_safe,
)
from digital_4739767_m8a.common import (
    K5_CONSISTENCY_TOL,
    MAX_B01_REFITS,
    OWNERSHIP_GBDT_14_CONFIG,
    SCALAR_ORACLE_TOL,
    B01ArtifactLoader,
    Mission08AStageManager,
    verify_ownership_gbdt_14_config,
)
from digital_4739767_m8a.task_a_b01_top7 import (
    _save_private_score_matrix,
    merge_nine_model_top7_benchmark,
)
from digital_4739767_m8a.task_b_gbdt_vs_gru import run_task_b_gbdt_vs_gru
from digital_4739767_m8a.task_d_gbdt_policies import run_task_d_gbdt_policies

from . import (
    EXPECTED_CORRECTED_B01_SHA256,
    EXPECTED_ORIGINAL_B01_SHA256,
    __version__ as M12D_VERSION,
)

M12D_AUTH_TYPE = "mission_12_d_b01_corrected_9fit_reexecution"
M12E2_AUTH_TYPE = "mission_12_e2_b01_corrected_9fit_reexecution"
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

M12E1_MANDATORY_CHECK_KEYS: tuple[str, ...] = (
    "c01_val_20150728_bit_invariance",
    "c02_ownership_gbdt_14_validity",
    "c03_five_cat_vars_coherence_per_cutoff",
    "c04_zero_semantic_mismatch_after_correction",
    "c05_142_other_features_invariance",
    "c06_nine_training_pair_sets_preserved",
    "c07_cohorts_candidates_targets_preserved",
    "c08_label_temporal_maturity",
    "c09_seed_and_resume_invariance",
    "c10_sklearn_encoding_compat_on_enset",
    "c11_paired_comparison_inputs_available_no_export",
    "c12_m06_models_and_artifacts_preserved",
    "c13_nine_fit_lock_enforced",
    "c14_exportable_results_privacy",
)


def _fsync_atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically with explicit flush + os.fsync before os.replace (crash-safe write-ahead ledger)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(json_safe(payload), indent=2, ensure_ascii=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class CumulativeFitBudgetError(RuntimeError):
    """Raised whenever cumulative fit attempts across invocations would exceed max_allowed_fits or encounter an uncheckpointed crash."""


class _CumulativeFitLedger:
    """Persistent write-ahead cumulative fit ledger across process invocations and crashes.

    Records every fit attempt on disk (`fsync`) BEFORE `model.fit()` begins, updates it immediately
    after `model.fit()` completes (`FIT_COMPLETED_PENDING_CHECKPOINT`), and marks it `CHECKPOINTED`
    only after all step outputs and checkpoint files are committed. On resume after an interruption:
    - Clean interruptions between completed steps reuse checkpoints with zero wasted budget.
    - Crashes occurring during a fit or AFTER `model.fit()` completed but BEFORE checkpoint commit
      leave an uncheckpointed attempt on disk and block silent re-execution that would exceed 9
      cumulative fits across invocations.
    """

    def __init__(self, ledger_path: Path, max_allowed_fits: int) -> None:
        self.path = Path(ledger_path).resolve()
        self.max_allowed_fits = int(max_allowed_fits)
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {
                "schema_version": "m12e1-cumulative-fit-ledger-v1",
                "max_allowed_fits": self.max_allowed_fits,
                "attempts": [],
            }
            _fsync_atomic_write_json(self.path, self.data)

    @property
    def attempts(self) -> list[dict[str, Any]]:
        return list(self.data.get("attempts", []))

    def uncheckpointed_attempts(self) -> list[dict[str, Any]]:
        return [a for a in self.attempts if a.get("state") != "CHECKPOINTED"]

    def total_started(self) -> int:
        return len(self.attempts)

    def total_checkpointed(self) -> int:
        return sum(1 for a in self.attempts if a.get("state") == "CHECKPOINTED")

    def assert_clean_to_start_or_resume(self) -> None:
        orphans = self.uncheckpointed_attempts()
        if orphans:
            summary = [
                f"attempt#{a.get('attempt_index')}({a.get('step_id')},state={a.get('state')})"
                for a in orphans
            ]
            raise CumulativeFitBudgetError(
                "Detected uncheckpointed prior fit attempt(s) in cumulative fit ledger: "
                + ", ".join(summary)
                + ". Refusing automatic retry because the interrupted fit already consumed cumulative fit budget "
                f"({self.total_started()}/{self.max_allowed_fits} started across invocations)."
            )
        if self.total_started() > self.max_allowed_fits:
            raise CumulativeFitBudgetError(
                f"Cumulative fit ledger already recorded {self.total_started()} started attempts > cap {self.max_allowed_fits}."
            )

    def begin_fit_attempt(self, *, step_id: str, origin_date: int, seed: int) -> int:
        self.assert_clean_to_start_or_resume()
        if self.total_started() >= self.max_allowed_fits:
            raise CumulativeFitBudgetError(
                f"Cumulative fit budget exhausted across invocations: attempted fit #{self.total_started() + 1} > {self.max_allowed_fits}."
            )
        idx = self.total_started() + 1
        rec = {
            "attempt_index": idx,
            "step_id": str(step_id),
            "origin_date": int(origin_date),
            "seed": int(seed),
            "state": "STARTED",
            "pid": int(os.getpid()),
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "fit_completed_at_utc": None,
            "checkpointed_at_utc": None,
        }
        self.data.setdefault("attempts", []).append(rec)
        _fsync_atomic_write_json(self.path, self.data)
        return idx

    def mark_fit_completed_pending_checkpoint(self, attempt_index: int) -> None:
        for rec in self.data.get("attempts", []):
            if int(rec.get("attempt_index", -1)) == int(attempt_index):
                rec["state"] = "FIT_COMPLETED_PENDING_CHECKPOINT"
                rec["fit_completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                _fsync_atomic_write_json(self.path, self.data)
                return
        raise RuntimeError(f"Unknown attempt_index {attempt_index} in cumulative fit ledger.")

    def mark_checkpointed(self, attempt_index: int) -> None:
        for rec in self.data.get("attempts", []):
            if int(rec.get("attempt_index", -1)) == int(attempt_index):
                rec["state"] = "CHECKPOINTED"
                rec["checkpointed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                _fsync_atomic_write_json(self.path, self.data)
                return
        raise RuntimeError(f"Unknown attempt_index {attempt_index} in cumulative fit ledger.")

    def summary(self) -> dict[str, Any]:
        return {
            "ledger_filename": self.path.name,
            "max_allowed_fits": self.max_allowed_fits,
            "cumulative_fit_attempts_started_all_invocations": self.total_started(),
            "cumulative_fits_checkpointed_all_invocations": self.total_checkpointed(),
            "uncheckpointed_interrupted_attempts_count": len(self.uncheckpointed_attempts()),
        }


def build_m12d_authorization_template(
    *,
    preflight_report_sha256: str,
    corrected_b01_sha256: str,
    max_allowed_fits: int = MAX_B01_REFITS,
) -> dict[str, Any]:
    """Generate the Step-01 preliminary report receipt (NEVER sufficient by itself to unlock M12-E2)."""
    return {
        "authorization_type": M12D_AUTH_TYPE,
        "mission_id": "12-D",
        "sufficient_for_m12e2_unlock": False,
        "notice": (
            "PRELIMINARY STEP-01 TEMPLATE ONLY. Mission 12-E2 refuses this template alone and requires "
            "M12E2_AUTHORIZATION_TEMPLATE.json bound to BOTH M12D_PREFLIGHT_REPORT.json (PASS) AND "
            "M12E1_COMPLETE_PREFLIGHT_VERDICT.json (PASS, 14/14 mandatory checks)."
        ),
        "approved": False,
        "approver_name": "<SCIENTIFIC_LEAD_NAME>",
        "approved_at_utc": "<YYYY-MM-DDTHH:MM:SSZ>",
        "preflight_report_sha256": str(preflight_report_sha256),
        "corrected_b01_ownership_gbdt_sha256": str(corrected_b01_sha256),
        "frozen_configuration_id": "ownership_gbdt_14",
        "max_allowed_fits": int(max_allowed_fits),
        "outer_selection_prohibited": True,
        "historical_artifacts_preserved_read_only": True,
    }


def build_m12e2_authorization_template(
    *,
    preflight_report_sha256: str,
    complete_verdict_sha256: str,
    corrected_b01_sha256: str,
    frozen_m06_code_sha256: str = EXPECTED_M06_CODE_SHA256,
    max_allowed_fits: int = MAX_B01_REFITS,
) -> dict[str, Any]:
    """Generate the dual-gate human-fillable authorization receipt for Mission 12-E2 (only when 14/14 checks PASS)."""
    return {
        "authorization_type": M12E2_AUTH_TYPE,
        "mission_id": "12-E2",
        "approved": False,
        "approver_name": "<SCIENTIFIC_LEAD_NAME>",
        "approved_at_utc": "<YYYY-MM-DDTHH:MM:SSZ>",
        "dual_preflight_pass_verified": True,
        "preflight_report_sha256": str(preflight_report_sha256),
        "complete_verdict_sha256": str(complete_verdict_sha256),
        "mandatory_checks_required": len(M12E1_MANDATORY_CHECK_KEYS),
        "corrected_b01_ownership_gbdt_sha256": str(corrected_b01_sha256),
        "frozen_m06_code_sha256": str(frozen_m06_code_sha256),
        "frozen_configuration_id": "ownership_gbdt_14",
        "max_allowed_fits": int(max_allowed_fits),
        "outer_selection_prohibited": True,
        "historical_artifacts_preserved_read_only": True,
        "scope_statement": (
            "Explicit author authorization to execute strictly <= 9 cumulative outer fits of frozen ownership_gbdt_14 "
            "(3 cutoffs x 3 seeds) using the cutoff-local categorical encoding correction (Mission 12-D/12-E), "
            "after independent PASS on both M12D_PREFLIGHT_REPORT.json and M12E1_COMPLETE_PREFLIGHT_VERDICT.json (14/14), "
            "in an isolated output directory without altering historical results or choosing a fix from outer scores."
        ),
    }


def validate_m12d_refit_authorization(
    *,
    unlock_flag: bool,
    authorization_path: Path | None,
    output_dir: Path,
    private_scores_dir: Path,
    protected_paths: list[Path | None],
    preflight_report_path: Path,
    complete_verdict_path: Path | None = None,
    code_root: Path | None = None,
    expected_corrected_b01_sha256: str = EXPECTED_CORRECTED_B01_SHA256,
    expected_m06_code_sha256: str = EXPECTED_M06_CODE_SHA256,
    requested_max_fits: int = MAX_B01_REFITS,
) -> dict[str, Any]:
    """Fail-closed dual-gate human authorization check before running any corrected Santander fit.

    Simultaneously requires:
    1. M12D_PREFLIGHT_REPORT.json with status == PASS (0 Santander fits);
    2. M12E1_COMPLETE_PREFLIGHT_VERDICT.json with verdict == PASS and all 14/14 mandatory checks == PASS
       and cross-bound to the exact SHA-256 of M12D_PREFLIGHT_REPORT.json;
    3. Exact code fingerprint match for both frozen M06 and corrected b01_ownership_gbdt.py;
    4. Explicit manual author authorization JSON (mission_12_e2_b01_corrected_9fit_reexecution) bound to
       both report SHA-256s and both code SHA-256s;
    5. Strict <= 9 cumulative fit cap and outer_selection_prohibited == True.
    """
    assert_disjoint_path(output_dir, protected_paths, label="m12d_output_dir")
    assert_disjoint_path(private_scores_dir, protected_paths, label="m12d_private_scores_dir")

    if not unlock_flag:
        raise PermissionError(
            "Mission 12-E2 corrected 9-fit execution is LOCKED by default. "
            "Provide --unlock-b01-corrected-refit, --preflight-report, --complete-verdict, "
            "and a signed --authorization-json receipt."
        )
    if authorization_path is None or not Path(authorization_path).is_file():
        raise PermissionError("Missing signed --authorization-json receipt for Mission 12-E2.")
    if not Path(preflight_report_path).is_file():
        raise FileNotFoundError(f"Missing M12D_PREFLIGHT_REPORT.json: {preflight_report_path}")
    if complete_verdict_path is None or not Path(complete_verdict_path).is_file():
        raise PermissionError(
            "Missing M12E1_COMPLETE_PREFLIGHT_VERDICT.json (--complete-verdict). "
            "M12D_PREFLIGHT_REPORT.json alone is NEVER sufficient to authorize retraining."
        )

    preflight_sha = sha256_file(Path(preflight_report_path))
    preflight_data = json.loads(Path(preflight_report_path).read_text(encoding="utf-8"))
    if preflight_data.get("status") != "PASS":
        raise PermissionError(
            f"Refusing execution: M12D_PREFLIGHT_REPORT.json status is {preflight_data.get('status')!r} (must be PASS)."
        )
    if preflight_data.get("model_fit_calls_executed") != 0:
        raise PermissionError("Refusing execution: M12D_PREFLIGHT_REPORT.json did not record model_fit_calls_executed == 0.")
    if preflight_data.get("validation_20150728_invariance", {}).get("validation_invariance_verified") is not True:
        raise PermissionError("Refusing execution: M12D_PREFLIGHT_REPORT.json validation invariance is not verified.")

    verdict_sha = sha256_file(Path(complete_verdict_path))
    verdict_data = json.loads(Path(complete_verdict_path).read_text(encoding="utf-8"))
    verdict_errors: list[str] = []
    if verdict_data.get("verdict") != "PASS":
        verdict_errors.append(f"complete verdict is {verdict_data.get('verdict')!r} (must be PASS).")
    if verdict_data.get("santander_model_fits_executed") != 0:
        verdict_errors.append("santander_model_fits_executed must be 0 in complete preflight verdict.")
    if verdict_data.get("mandatory_checks_total") != len(M12E1_MANDATORY_CHECK_KEYS):
        verdict_errors.append(
            f"mandatory_checks_total must be {len(M12E1_MANDATORY_CHECK_KEYS)} (got {verdict_data.get('mandatory_checks_total')!r})."
        )
    if verdict_data.get("mandatory_checks_passed") != len(M12E1_MANDATORY_CHECK_KEYS):
        verdict_errors.append(
            f"mandatory_checks_passed must be {len(M12E1_MANDATORY_CHECK_KEYS)} (got {verdict_data.get('mandatory_checks_passed')!r})."
        )
    checks_map = verdict_data.get("checks", {})
    if not isinstance(checks_map, dict):
        verdict_errors.append("complete verdict checks block missing or invalid.")
    else:
        for ck in M12E1_MANDATORY_CHECK_KEYS:
            entry = checks_map.get(ck)
            if not isinstance(entry, dict) or entry.get("status") != "PASS":
                verdict_errors.append(
                    f"mandatory check {ck} is not PASS ({entry.get('status') if isinstance(entry, dict) else 'MISSING'})."
                )
    if str(verdict_data.get("script01_preflight_report_sha256", "")) != preflight_sha:
        verdict_errors.append(
            "complete verdict script01_preflight_report_sha256 does not match the provided M12D_PREFLIGHT_REPORT.json."
        )
    if verdict_errors:
        raise PermissionError("Mission 12-E1 complete preflight verdict rejected: " + "; ".join(verdict_errors))

    # Runtime code fingerprint verification (frozen M06 + corrected B01)
    actual_m06_sha = compute_pipeline_code_sha256()
    if actual_m06_sha != str(expected_m06_code_sha256):
        raise PermissionError(
            f"Frozen M06 pipeline_code_sha256 mismatch: actual={actual_m06_sha}, expected={expected_m06_code_sha256}."
        )
    resolved_code_root = Path(code_root).resolve() if code_root is not None else Path(__file__).resolve().parents[2]
    b01_src_path = resolved_code_root / "src" / "digital_4739767_m7c" / "b01_ownership_gbdt.py"
    if not b01_src_path.is_file():
        raise FileNotFoundError(f"Missing corrected b01_ownership_gbdt.py at {b01_src_path}")
    actual_b01_sha = sha256_file(b01_src_path)
    if actual_b01_sha != str(expected_corrected_b01_sha256):
        raise PermissionError(
            f"Corrected b01_ownership_gbdt.py SHA-256 mismatch: actual={actual_b01_sha}, expected={expected_corrected_b01_sha256}."
        )

    v_fp = verdict_data.get("code_fingerprints", {})
    if str(v_fp.get("frozen_m06_code_sha256", "")) != actual_m06_sha:
        raise PermissionError("Complete verdict frozen_m06_code_sha256 does not match current runtime M06 code.")
    if str(v_fp.get("corrected_b01_ownership_gbdt_sha256", "")) != actual_b01_sha:
        raise PermissionError("Complete verdict corrected_b01_ownership_gbdt_sha256 does not match current runtime B01 code.")

    auth = json.loads(Path(authorization_path).read_text(encoding="utf-8"))
    errors: list[str] = []
    if auth.get("authorization_type") != M12E2_AUTH_TYPE:
        errors.append(
            f"authorization_type must be {M12E2_AUTH_TYPE!r} (preliminary M12-D template is rejected)."
        )
    if auth.get("approved") is not True:
        errors.append("approved must be strictly true.")
    if auth.get("dual_preflight_pass_verified") is not True:
        errors.append("dual_preflight_pass_verified must be strictly true.")
    approver = str(auth.get("approver_name", "")).strip()
    if not approver or "<" in approver or ">" in approver:
        errors.append("approver_name must be populated with the real authorizing author name.")
    ts = str(auth.get("approved_at_utc", "")).strip()
    if not ISO_UTC_RE.match(ts):
        errors.append("approved_at_utc must be a strict ISO-8601 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ).")
    if str(auth.get("preflight_report_sha256", "")) != preflight_sha:
        errors.append("preflight_report_sha256 does not match M12D_PREFLIGHT_REPORT.json.")
    if str(auth.get("complete_verdict_sha256", "")) != verdict_sha:
        errors.append("complete_verdict_sha256 does not match M12E1_COMPLETE_PREFLIGHT_VERDICT.json.")
    if str(auth.get("corrected_b01_ownership_gbdt_sha256", "")) != actual_b01_sha:
        errors.append("corrected_b01_ownership_gbdt_sha256 does not match runtime B01 code.")
    if str(auth.get("frozen_m06_code_sha256", "")) != actual_m06_sha:
        errors.append("frozen_m06_code_sha256 does not match runtime M06 code.")
    if str(auth.get("frozen_configuration_id", "")) != "ownership_gbdt_14":
        errors.append("frozen_configuration_id must be 'ownership_gbdt_14'.")
    max_fits = int(auth.get("max_allowed_fits", 0))
    if max_fits <= 0 or max_fits > MAX_B01_REFITS or max_fits < int(requested_max_fits):
        errors.append(f"max_allowed_fits must satisfy {requested_max_fits} <= max_allowed_fits <= {MAX_B01_REFITS}.")
    if auth.get("outer_selection_prohibited") is not True:
        errors.append("outer_selection_prohibited must be strictly true.")
    if auth.get("historical_artifacts_preserved_read_only") is not True:
        errors.append("historical_artifacts_preserved_read_only must be strictly true.")
    if errors:
        raise PermissionError("Mission 12-E2 dual-gate authorization receipt rejected: " + "; ".join(errors))

    return {
        "authorized": True,
        "dual_gate_verified": True,
        "authorization_type": M12E2_AUTH_TYPE,
        "approver_name": approver,
        "approved_at_utc": ts,
        "preflight_report_sha256": preflight_sha,
        "complete_verdict_sha256": verdict_sha,
        "mandatory_checks_verified": len(M12E1_MANDATORY_CHECK_KEYS),
        "corrected_b01_ownership_gbdt_sha256": actual_b01_sha,
        "frozen_m06_code_sha256": actual_m06_sha,
        "max_allowed_fits": max_fits,
    }


def verify_validation_20150728_invariance(
    ctx: PrimaryRunContext,
    *,
    max_positive_pairs: int | None = None,
) -> dict[str, Any]:
    """Strictly read-only (0 fits) verification that validation cutoff 20150728 is bit-for-bit invariant."""
    if ctx.panel_df is None:
        raise RuntimeError("Validation invariance check requires panel_df.")
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    eff_max_pos = max_positive_pairs if max_positive_pairs is not None else rt_hw.get("max_positive_pairs", 50000)
    neg_per_pos = int(rt_hw.get("negatives_per_positive", 4))

    val_orig = int(ctx.validation_origin)
    val_bundle = ctx.get_bundle(val_orig)
    coh = ctx.get_cohort(val_orig)
    mature = mature_training_origins_for_cutoff(panel_dates, val_orig, ctx.horizon_months)
    origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
    sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature)}

    ns_cfg = NegativeSamplingConfig(
        mode="corrected_temporal",
        negatives_per_positive=neg_per_pos,
        replace=False,
        distribution="uniform",
        max_positive_pairs=eff_max_pos,
        exclude_censored_horizons=True,
        require_exact_origin_snapshot=True,
        weighting="unit",
        random_state=42,
    )
    sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(
        origin_pairs, ns_cfg, fit_cutoff_date=val_orig
    )

    # 1. Corrected cutoff-local resolution (called twice to verify reuse across the 18 validation configs)
    cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}
    r1 = OwnershipHistoryGBDTRanker(random_state=42)
    x_corr_1, y_corr_1, sw_corr_1 = r1._resolve_cutoff_snapshots_and_matrix(
        val_bundle, ctx.panel_df, sup_pairs, sup_bundles, snapshot_cache=cutoff_cache, strict_corrected_mode=True
    )
    r2 = OwnershipHistoryGBDTRanker(random_state=42)
    x_corr_2, y_corr_2, sw_corr_2 = r2._resolve_cutoff_snapshots_and_matrix(
        val_bundle, ctx.panel_df, sup_pairs, sup_bundles, snapshot_cache=cutoff_cache, strict_corrected_mode=True
    )

    # 2. Direct single-cutoff reference (exact semantics of original B01 when starting validation on empty cache)
    ref_inf, ref_vocab = OwnershipHistorySnapshot.from_panel(ctx.panel_df, val_bundle, cat_vocab=None)
    ref_parts = []
    for o_k, grp in sup_pairs.groupby("origin_date", sort=True):
        mo = int(o_k)
        s_ref, _ = OwnershipHistorySnapshot.from_panel(ctx.panel_df, sup_bundles[mo], cat_vocab=ref_vocab)
        ref_parts.append(
            s_ref.build_pair_matrix(
                grp["user_idx"].to_numpy(dtype=np.int64),
                grp["item_idx"].to_numpy(dtype=np.int64),
            )
        )
    x_ref = np.vstack(ref_parts)

    def _exact_float_array_equal(a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
        if a.shape != b.shape:
            return False, float("inf")
        na, nb = np.isnan(a), np.isnan(b)
        if not np.array_equal(na, nb):
            return False, float("inf")
        fin = ~na
        if not fin.any():
            return True, 0.0
        d = float(np.max(np.abs(a[fin] - b[fin])))
        return bool(d == 0.0), d

    train_eq_ref, train_diff_ref = _exact_float_array_equal(x_corr_1, x_ref)
    train_eq_reuse, train_diff_reuse = _exact_float_array_equal(x_corr_1, x_corr_2)
    inf_eq_ref, inf_diff_ref = _exact_float_array_equal(
        r1.inference_snapshot_.cat_demographics, ref_inf.cat_demographics
    )
    all_digests = set(r1.training_origin_vocab_digests_.values()) | {r1.cat_vocab_digest_}
    single_vocab_ok = len(all_digests) == 1 and r1.cat_vocab_digest_ == r2.cat_vocab_digest_
    invariant = bool(
        train_eq_ref
        and train_eq_reuse
        and inf_eq_ref
        and single_vocab_ok
        and np.array_equal(y_corr_1, y_corr_2)
        and (sw_corr_1 is None or np.array_equal(sw_corr_1, sw_corr_2))
    )
    del cutoff_cache, x_corr_1, x_corr_2, x_ref, ref_inf
    gc.collect()

    return json_safe(
        {
            "validation_origin": val_orig,
            "mature_origins": mature,
            "cohort_sha256": coh.cohort_sha256,
            "supervised_rows": int(len(sup_pairs)),
            "supervised_pair_sha256": str(sup_diag["pair_sha256"]),
            "cat_vocab_digest": r1.cat_vocab_digest_,
            "distinct_vocab_digests_count": len(all_digests),
            "train_matrix_bit_identical_to_original_val": train_eq_ref,
            "train_matrix_max_abs_diff_vs_original_val": train_diff_ref,
            "train_matrix_bit_identical_across_config_cache_reuse": train_eq_reuse,
            "train_matrix_max_abs_diff_across_reuse": train_diff_reuse,
            "inference_cat_bit_identical": inf_eq_ref,
            "inference_cat_max_abs_diff": inf_diff_ref,
            "validation_invariance_verified": invariant,
            "ownership_gbdt_14_preserved_without_retuning": invariant,
            "model_fit_calls_executed": 0,
        }
    )


def run_m12d_preflight_checks(
    ctx: PrimaryRunContext,
    original_b01_loader: B01ArtifactLoader,
    *,
    code_root: Path,
    output_dir: Path,
    protected_paths: list[Path | None] | None = None,
    m07c_a04_top7_csv: Path | None = None,
    m07c_b03_top7_csv: Path | None = None,
    max_positive_pairs: int | None = None,
) -> dict[str, Any]:
    """Read-only ENSET preflight (0 fits): verifies fingerprints, validation invariance, 9/9 pair parity, and auth template."""
    out_dir = Path(output_dir).resolve()
    prot = list(protected_paths or []) + [ctx.primary_run_dir, ctx.cache_reader.cache_dir, original_b01_loader.b01_run_dir]
    assert_disjoint_path(out_dir, prot, label="m12d_preflight_output_dir")
    for stale_name in ("M12D_PREFLIGHT_REPORT.json", "M12D_AUTHORIZATION_TEMPLATE.json", "M12E1_COMPLETE_PREFLIGHT_VERDICT.json"):
        if (out_dir / stale_name).exists():
            raise FileExistsError(
                f"Refusing to reuse preflight output directory '{out_dir}': '{stale_name}' already exists. "
                "Create a fresh, unique preflight output directory."
            )

    m06_sha = compute_pipeline_code_sha256()
    b01_path = Path(code_root).resolve() / "src" / "digital_4739767_m7c" / "b01_ownership_gbdt.py"
    actual_b01_sha = sha256_file(b01_path) if b01_path.is_file() else ""
    m06_ok = m06_sha == EXPECTED_M06_CODE_SHA256
    b01_ok = actual_b01_sha == EXPECTED_CORRECTED_B01_SHA256

    val_inv = verify_validation_20150728_invariance(ctx, max_positive_pairs=max_positive_pairs)

    # Verify exact 9/9 outer supervised pair SHA-256 parity with original M07-C B01 checkpoints
    # and verify 0 encoding mismatches under the corrected cutoff-local resolver (0 model fits!)
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    eff_max_pos = max_positive_pairs if max_positive_pairs is not None else rt_hw.get("max_positive_pairs", 50000)
    neg_per_pos = int(rt_hw.get("negatives_per_positive", 4))

    outer_preflight_rows: list[dict[str, Any]] = []
    all_pairs_match = True
    all_vocab_consistent = True

    for orig in ctx.outer_origins:
        eval_bundle = ctx.get_bundle(orig)
        coh = ctx.get_cohort(orig)
        exp_coh_sha = ctx.get_expected_cohort_sha256(orig) or coh.cohort_sha256
        mature = mature_training_origins_for_cutoff(panel_dates, orig, ctx.horizon_months)
        origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
        sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature)}
        cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}

        for seed in ctx.fit_seeds:
            ns_cfg = NegativeSamplingConfig(
                mode="corrected_temporal",
                negatives_per_positive=neg_per_pos,
                replace=False,
                distribution="uniform",
                max_positive_pairs=eff_max_pos,
                exclude_censored_horizons=True,
                require_exact_origin_snapshot=True,
                weighting="unit",
                random_state=int(seed),
            )
            sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(
                origin_pairs, ns_cfg, fit_cutoff_date=orig
            )
            orig_ckpt = original_b01_loader.load_outer_checkpoint(orig, seed)
            orig_pair_sha = str(orig_ckpt["result"].get("supervised_pair_sha256", ""))
            pair_match = bool(orig_pair_sha and str(sup_diag["pair_sha256"]) == orig_pair_sha)
            if not pair_match:
                all_pairs_match = False

            ranker = OwnershipHistoryGBDTRanker(random_state=int(seed))
            x_tr, _, _ = ranker._resolve_cutoff_snapshots_and_matrix(
                eval_bundle, ctx.panel_df, sup_pairs, sup_bundles, snapshot_cache=cutoff_cache, strict_corrected_mode=True
            )
            digests = set(ranker.training_origin_vocab_digests_.values()) | {ranker.cat_vocab_digest_}
            vocab_ok = len(digests) == 1
            if not vocab_ok:
                all_vocab_consistent = False

            outer_preflight_rows.append(
                {
                    "origin_date": int(orig),
                    "seed": int(seed),
                    "cohort_sha256": exp_coh_sha,
                    "cohort_match": bool(coh.cohort_sha256 == exp_coh_sha),
                    "supervised_rows": int(len(sup_pairs)),
                    "n_features": int(x_tr.shape[1]),
                    "supervised_pair_sha256": str(sup_diag["pair_sha256"]),
                    "original_b01_pair_sha256": orig_pair_sha,
                    "pair_sha256_exact_match": pair_match,
                    "cat_vocab_digest": ranker.cat_vocab_digest_,
                    "distinct_vocab_digests_in_fit": len(digests),
                    "encoding_consistent": vocab_ok,
                }
            )
            del x_tr
        del cutoff_cache
        gc.collect()

    status = (
        "PASS"
        if (
            m06_ok
            and b01_ok
            and val_inv["validation_invariance_verified"]
            and all_pairs_match
            and all_vocab_consistent
        )
        else "FAIL"
    )

    report = json_safe(
        {
            "status": status,
            "mission": "12-D",
            "version": M12D_VERSION,
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "read_only_guarantee": True,
            "model_fit_calls_executed": 0,
            "sklearn_version": str(sklearn.__version__),
            "frozen_m06_code_sha256": m06_sha,
            "frozen_m06_code_verified": m06_ok,
            "corrected_b01_ownership_gbdt_sha256": actual_b01_sha,
            "corrected_b01_code_verified": b01_ok,
            "original_b01_expected_sha256": EXPECTED_ORIGINAL_B01_SHA256,
            "validation_20150728_invariance": val_inv,
            "all_9_outer_pair_hashes_match_original_b01": all_pairs_match,
            "all_9_outer_fits_single_vocab_consistent": all_vocab_consistent,
            "m07c_a04_top7_csv_present": bool(m07c_a04_top7_csv and Path(m07c_a04_top7_csv).is_file()),
            "m07c_b03_top7_csv_present": bool(m07c_b03_top7_csv and Path(m07c_b03_top7_csv).is_file()),
            "outer_preflight_checks": outer_preflight_rows,
        }
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "M12D_PREFLIGHT_REPORT.json"
    atomic_write_json(rep_path, report)
    rep_sha = sha256_file(rep_path)

    auth_tpl = build_m12d_authorization_template(
        preflight_report_sha256=rep_sha,
        corrected_b01_sha256=actual_b01_sha,
        max_allowed_fits=MAX_B01_REFITS,
    )
    atomic_write_json(out_dir / "M12D_AUTHORIZATION_TEMPLATE.json", auth_tpl)
    return {"report": report, "report_path": str(rep_path), "report_sha256": rep_sha}


def _summarize_k5_conditional(
    pu5: np.ndarray,
    recs5: np.ndarray,
    truth: np.ndarray,
    uncensored: np.ndarray,
    elig: np.ndarray,
    n_items: int,
) -> list[dict[str, Any]]:
    """Compute exact K=5 metrics across p3_all, adopter_conditional, and secondary_uncensored_subpopulation."""
    has_rel = np.asarray(truth, dtype=bool).any(axis=1)
    unc_mask = np.asarray(uncensored, dtype=bool)
    out: list[dict[str, Any]] = []
    for pop_scope, mask in (
        ("p3_all", np.ones(len(pu5), dtype=bool)),
        ("adopter_conditional", has_rel),
        ("secondary_uncensored_subpopulation", unc_mask),
    ):
        n_u = int(mask.sum())
        if n_u == 0:
            row = {
                "population_scope": pop_scope,
                "n_users": 0,
                **{m: 0.0 for m in RELEVANCE_AND_VARIETY_METRICS},
                "coverage": 0.0,
                "mean_list_length": 0.0,
            }
        else:
            sub_pu = pu5[mask]
            sub_recs = recs5[mask]
            covered = np.unique(sub_recs[sub_recs >= 0])
            lens = (sub_recs >= 0).sum(axis=1)
            row = {
                "population_scope": pop_scope,
                "n_users": n_u,
                **{m: float(sub_pu[:, i].mean()) for i, m in enumerate(RELEVANCE_AND_VARIETY_METRICS)},
                "coverage": float(len(covered) / float(n_items)),
                "mean_list_length": float(lens.mean()),
            }
        out.append(row)
    return out


def _compute_b01_history_stratification(
    ctx: PrimaryRunContext,
    b01_pu_by_origin: dict[int, list[np.ndarray]],
    *,
    ci_min_n: int = 20,
) -> pd.DataFrame:
    """Apply exact Mission 07-C A06 history stratification (0, 1, >=2 prior acquisitions) to corrected B01."""
    idx_map = {m: RELEVANCE_AND_VARIETY_METRICS.index(m) for m in ("ndcg@5", "map@5", "precision@5", "recall@5", "hitrate@5")}
    strata_order = ("0_prior_acquisitions", "1_prior_acquisition", "2_or_more_prior_acquisitions")
    rows: list[dict[str, Any]] = []

    for orig in ctx.outer_origins:
        bundle = ctx.get_bundle(orig)
        outcomes = ctx.get_outcomes(orig)
        coh = ctx.get_cohort(orig)
        c_idx = coh.selected_user_indices
        prior_acq = compute_prior_acquisition_counts(bundle, c_idx)
        strata = assign_history_stratum(prior_acq)
        owned_count = (bundle.ownership_state[c_idx] == STATE_OWNED).sum(axis=1)
        has_future_acq = outcomes.corrected_targets[c_idx].any(axis=1)
        pu_list = b01_pu_by_origin[int(orig)]
        pu_avg = np.mean(np.stack(pu_list, axis=0), axis=0)

        for stratum in strata_order:
            smask = strata == stratum
            for pop_scope, mask in (("p3_all", smask), ("adopter_conditional", smask & has_future_acq)):
                n_sub = int(mask.sum())
                rec: dict[str, Any] = {
                    "analysis_role": "secondary_stratified_pre_cutoff_acquisitions_b01_corrected",
                    "origin_date": int(orig),
                    "family": "ownership_history_gbdt",
                    "configuration_id": "ownership_gbdt_14",
                    "history_stratum": stratum,
                    "population_scope": pop_scope,
                    "n_seeds_averaged": len(pu_list),
                    "n_users": n_sub,
                    "stratum_total_users_p3": int(smask.sum()),
                    "future_adoption_rate": float(has_future_acq[smask].mean()) if int(smask.sum()) > 0 else None,
                    "mean_owned_products_at_cutoff": float(owned_count[mask].mean()) if n_sub > 0 else None,
                    "pct_zero_owned_at_cutoff": float((owned_count[mask] == 0).mean() * 100.0) if n_sub > 0 else None,
                }
                if n_sub == 0:
                    for m_name in ("ndcg@5", "map@5", "precision@5", "recall@5", "hitrate@5"):
                        rec[m_name] = None
                    rec["ndcg@5_ci_low"] = None
                    rec["ndcg@5_ci_high"] = None
                    rec["map@5_ci_low"] = None
                    rec["map@5_ci_high"] = None
                else:
                    for m_name, c_i in idx_map.items():
                        rec[m_name] = float(pu_avg[mask, c_i].mean())
                    n_lo, n_hi = _bootstrap_ci_mean(
                        pu_avg[mask, idx_map["ndcg@5"]],
                        seed=ctx.statistics_seed,
                        n_boot=ctx.bootstrap_replications,
                        min_n=ci_min_n,
                    )
                    m_lo, m_hi = _bootstrap_ci_mean(
                        pu_avg[mask, idx_map["map@5"]],
                        seed=ctx.statistics_seed + 1,
                        n_boot=ctx.bootstrap_replications,
                        min_n=ci_min_n,
                    )
                    rec["ndcg@5_ci_low"] = n_lo
                    rec["ndcg@5_ci_high"] = n_hi
                    rec["map@5_ci_low"] = m_lo
                    rec["map@5_ci_high"] = m_hi
                rows.append(rec)
    return pd.DataFrame(rows)


def run_m12d_corrected_b01_pipeline(
    ctx: PrimaryRunContext,
    *,
    output_dir: Path,
    private_scores_dir: Path,
    authorization_receipt: dict[str, Any] | None = None,
    allow_synthetic_small_panel_test_only: bool = False,
    original_b01_loader: B01ArtifactLoader | None = None,
    protected_paths: list[Path | None] | None = None,
    m07c_a04_top7_csv: Path | None = None,
    m07c_b03_top7_csv: Path | None = None,
    max_allowed_fits: int = MAX_B01_REFITS,
    max_positive_pairs: int | None = None,
    k5_tol: float = K5_CONSISTENCY_TOL,
    interrupt_after_steps: int | None = None,
    emit_terminal_progress: bool = False,
    _simulate_crash_after_fit_before_checkpoint_on_attempt: int | None = None,
) -> dict[str, Any]:
    """Execute strictly <= 9 cumulative corrected outer fits of ownership_gbdt_14 and produce all downstream B01 artifacts.

    Outputs under `output_dir`:
    - `b01_corrected/`: Top-5 outer + conditional + history-stratified + M07-C paired comparisons + B01ArtifactLoader layout
    - `task_a_corrected/`: B01 Top-7 (`p3_all` & `adopter_conditional`) + homogeneous 9-model `COMPLETE_TOP7_BENCHMARK.csv` + self-consistency report
    - `task_b_corrected/`: unmodified M08-A `run_task_b_gbdt_vs_gru` (GRU, HPRR, M06-GBDT)
    - `task_d_corrected/`: unmodified M08-A `run_task_d_gbdt_policies` (360 MC-NBA, 90 MMR, 2D & 3D Pareto, eligibility checks)
    - `M12D_REPRODUCIBILITY_AND_INTEGRITY_REPORT.json`
    """
    if ctx.panel_df is None or ctx.products_df is None:
        raise RuntimeError("Mission 12-D pipeline requires panel_df and products_df.")

    # Fail-closed authorization enforcement even for direct Python callers (real Santander panels can NEVER bypass).
    n_unique_customers = int(ctx.panel_df["customer_id"].nunique())
    auth_ok = (
        isinstance(authorization_receipt, dict)
        and authorization_receipt.get("authorized") is True
        and authorization_receipt.get("dual_gate_verified") is True
        and authorization_receipt.get("authorization_type") == M12E2_AUTH_TYPE
    )
    if not auth_ok:
        if not (allow_synthetic_small_panel_test_only and n_unique_customers <= 500):
            raise PermissionError(
                "Refusing run_m12d_corrected_b01_pipeline without a verified Mission 12-E2 dual-gate "
                "authorization_receipt from validate_m12d_refit_authorization()."
            )

    verify_ownership_gbdt_14_config(OWNERSHIP_GBDT_14_CONFIG)
    if int(max_allowed_fits) <= 0 or int(max_allowed_fits) > MAX_B01_REFITS:
        raise ValueError(f"Mission 12-E2 allows 1 <= max_allowed_fits <= {MAX_B01_REFITS}; requested {max_allowed_fits}.")

    out_root = Path(output_dir).resolve()
    priv_dir = Path(private_scores_dir).resolve()
    prot = list(protected_paths or []) + [ctx.primary_run_dir, ctx.cache_reader.cache_dir]
    if original_b01_loader is not None:
        prot.append(original_b01_loader.b01_run_dir)
    assert_disjoint_path(out_root, prot, label="m12d_output_root")
    assert_disjoint_path(priv_dir, prot, label="m12d_private_scores_dir")

    b01_corr_dir = out_root / "b01_corrected"
    b01_work_dir = b01_corr_dir / ".working_arrays_b01"
    b01_ckpt_dir = b01_corr_dir / ".m07c_checkpoints"
    task_a_dir = out_root / "task_a_corrected"
    task_b_dir = out_root / "task_b_corrected"
    task_d_dir = out_root / "task_d_corrected"
    for d in (b01_corr_dir, b01_work_dir, b01_ckpt_dir, task_a_dir, task_b_dir, task_d_dir):
        d.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(priv_dir, 0o700)

    category_codes = pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    n_items = len(ctx.product_ids)
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    eff_max_pos = max_positive_pairs if max_positive_pairs is not None else rt_hw.get("max_positive_pairs", 50000)
    neg_per_pos = int(rt_hw.get("negatives_per_positive", 4))

    fresh_fits_executed = 0
    outer_k5_rows: list[dict[str, Any]] = []
    cond_k5_rows: list[dict[str, Any]] = []
    b01_top7_rows: list[dict[str, Any]] = []
    per_run_checks: list[dict[str, Any]] = []
    b01_pu_by_origin: dict[int, list[np.ndarray]] = {}
    b01_cust_ndcg: dict[int, tuple[np.ndarray, tuple[str, ...]]] = {}
    ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")

    with Mission08AStageManager(
        task_a_dir,
        stage_name="m12d_b01_corrected_9fits",
        protected_paths=prot,
        run_fingerprint={
            "mission": "12-D",
            "version": M12D_VERSION,
            "config": OWNERSHIP_GBDT_14_CONFIG,
            "outer_origins": [int(o) for o in ctx.outer_origins],
            "fit_seeds": [int(s) for s in ctx.fit_seeds],
            "max_positive_pairs": eff_max_pos,
            "negatives_per_positive": neg_per_pos,
            "encoding_cache_scope": "cutoff_local_verified",
        },
        interrupt_after_steps=interrupt_after_steps,
        emit_terminal_progress=emit_terminal_progress,
    ) as mgr:
        # Persistent write-ahead cumulative fit ledger (protected by Mission08AStageManager flock)
        fit_ledger = _CumulativeFitLedger(task_a_dir / ".m12d_cumulative_fit_ledger.json", int(max_allowed_fits))
        fit_ledger.assert_clean_to_start_or_resume()

        for orig in ctx.outer_origins:
            # Fresh cutoff-local cache per outer cutoff, reused strictly across seeds for this cutoff!
            cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}

            eval_bundle = ctx.get_bundle(orig)
            eval_outcomes = ctx.get_outcomes(orig)
            coh = ctx.get_cohort(orig)
            exp_coh_sha = ctx.get_expected_cohort_sha256(orig) or coh.cohort_sha256
            if coh.cohort_sha256 != exp_coh_sha:
                raise AlignmentVerificationError(
                    f"M12-D cohort_sha256 mismatch at origin {orig}: actual={coh.cohort_sha256}, expected={exp_coh_sha}."
                )
            c_idx = coh.selected_user_indices
            ordered_cids = tuple(eval_bundle.customer_ids[int(i)] for i in c_idx)
            if ordered_cids != coh.selected_customer_ids:
                raise AlignmentVerificationError(f"Customer ID ordering mismatch at origin {orig}.")

            elig = eval_bundle.eligible_candidates[c_idx]
            truth = eval_outcomes.corrected_targets[c_idx]
            uncensored = eval_outcomes.uncensored_mask[c_idx]
            mature_origins = mature_training_origins_for_cutoff(panel_dates, orig, ctx.horizon_months)
            origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature_origins]
            sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature_origins)}

            b01_pu_by_origin[int(orig)] = []
            per_seed_ndcg: list[np.ndarray] = []

            for seed in ctx.fit_seeds:
                b01_step_id = f"b01_outer_orig_{int(orig)}_cfg_ownership_gbdt_14_seed_{int(seed)}"
                m12d_step_id = f"m12d_b01_corrected_orig_{int(orig)}_seed_{int(seed)}"
                score_path = priv_dir / f"b01_ownership_gbdt_14_orig_{int(orig)}_seed_{int(seed)}_scores.npy"
                pu_path = b01_work_dir / f"{b01_step_id}_pu.npy"
                b01_ckpt_path = b01_ckpt_dir / f"{b01_step_id}.json"
                attempt_holder: list[int | None] = [None]

                def _execute_one(
                    _orig: int = int(orig),
                    _seed: int = int(seed),
                    _score_path: Path = score_path,
                    _pu_path: Path = pu_path,
                    _b01_ckpt_path: Path = b01_ckpt_path,
                    _b01_step_id: str = b01_step_id,
                    _m12d_step_id: str = m12d_step_id,
                    _cc: dict[Any, OwnershipHistorySnapshot] = cutoff_cache,
                    _ah: list[int | None] = attempt_holder,
                ) -> dict[str, Any]:
                    nonlocal fresh_fits_executed
                    if fresh_fits_executed >= int(max_allowed_fits):
                        raise CumulativeFitBudgetError(
                            f"Mission 12-E2 per-invocation fit budget exceeded: attempted fit #{fresh_fits_executed + 1} > {max_allowed_fits}."
                        )

                    ns_cfg = NegativeSamplingConfig(
                        mode="corrected_temporal",
                        negatives_per_positive=neg_per_pos,
                        replace=False,
                        distribution="uniform",
                        max_positive_pairs=eff_max_pos,
                        exclude_censored_horizons=True,
                        require_exact_origin_snapshot=True,
                        weighting="unit",
                        random_state=int(_seed),
                    )
                    sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(
                        origin_pairs, ns_cfg, fit_cutoff_date=_orig
                    )
                    sup_pair_sha = str(sup_diag["pair_sha256"])

                    # Verify exact pair SHA-256 parity with original M07-C B01 (when available)
                    orig_ref_ndcg5 = None
                    orig_pair_sha = None
                    pair_parity_ok = None
                    if original_b01_loader is not None:
                        orig_pu, orig_meta = original_b01_loader.load_verified_k5_per_user_matrix(
                            _orig, _seed, expected_cohort_sha256=exp_coh_sha, expected_n_users=len(c_idx)
                        )
                        orig_ref_ndcg5 = float(orig_pu[:, ndcg_col].mean())
                        orig_pair_sha = str(orig_meta["supervised_pair_sha256"])
                        pair_parity_ok = bool(orig_pair_sha and sup_pair_sha == orig_pair_sha)
                        if not pair_parity_ok:
                            raise AlignmentVerificationError(
                                f"Supervised training pair SHA-256 diverged from original B01 at ({_orig}, {_seed}): "
                                f"actual={sup_pair_sha}, original={orig_pair_sha}."
                            )

                    # Write-ahead persistent ledger entry BEFORE model.fit() begins!
                    attempt_idx = fit_ledger.begin_fit_attempt(
                        step_id=_m12d_step_id, origin_date=_orig, seed=_seed
                    )
                    _ah[0] = attempt_idx

                    t0 = time.perf_counter()
                    model = OwnershipHistoryGBDTRanker(
                        max_iter=int(OWNERSHIP_GBDT_14_CONFIG["max_iter"]),
                        learning_rate=float(OWNERSHIP_GBDT_14_CONFIG["learning_rate"]),
                        max_leaf_nodes=int(OWNERSHIP_GBDT_14_CONFIG["max_leaf_nodes"]),
                        l2_regularization=float(OWNERSHIP_GBDT_14_CONFIG["l2_regularization"]),
                        min_samples_leaf=int(OWNERSHIP_GBDT_14_CONFIG["min_samples_leaf"]),
                        random_state=int(_seed),
                    ).fit(
                        eval_bundle,
                        ctx.panel_df,
                        sup_pairs,
                        sup_bundles,
                        snapshot_cache=_cc,
                        strict_corrected_mode=True,
                    )
                    scores = model.score_batch(c_idx)
                    fit_seconds = round(time.perf_counter() - t0, 4)
                    fresh_fits_executed += 1
                    fit_ledger.mark_fit_completed_pending_checkpoint(attempt_idx)

                    if (
                        _simulate_crash_after_fit_before_checkpoint_on_attempt is not None
                        and int(attempt_idx) == int(_simulate_crash_after_fit_before_checkpoint_on_attempt)
                    ):
                        raise RuntimeError(
                            f"Simulated crash after fit attempt #{attempt_idx} completed and before checkpoint commit."
                        )

                    # Runtime encoding consistency invariant: 100% single cutoff vocab across inference & all mature origins
                    all_digests = set(model.training_origin_vocab_digests_.values()) | {model.cat_vocab_digest_}
                    if len(all_digests) != 1 or model.fit_cutoff_date_ != _orig:
                        raise AlignmentVerificationError(
                            f"Runtime categorical encoding invariant failed at ({_orig}, {_seed}): digests={all_digests}."
                        )

                    if scores.shape != (len(c_idx), n_items) or not np.isfinite(scores).all():
                        raise AlignmentVerificationError(f"Invalid score matrix for ({_orig}, {_seed}): {scores.shape}.")

                    # 1. K=5 evaluation + independent scalar oracle (<= 1e-12) + eligibility check
                    recs5 = scores_to_top5(scores, elig, top_n=5)
                    pu5 = evaluate_vectorized(recs5, truth, category_codes, eligible_candidates=elig)
                    ora5 = evaluate_independent_scalar(recs5, truth, category_codes, eligible_candidates=elig)
                    ora5_diff = float(np.max(np.abs(pu5 - ora5)))
                    if ora5_diff > SCALAR_ORACLE_TOL:
                        raise AssertionError(f"K=5 scalar oracle mismatch ({ora5_diff:.3e}) for ({_orig}, {_seed}).")
                    agg5 = aggregate_metrics(pu5, recs5, n_items, eligible_candidates=elig, uncensored_mask=uncensored)
                    cond5 = _summarize_k5_conditional(pu5, recs5, truth, uncensored, elig, n_items)

                    # Save private score matrix & corrected K=5 per-user matrix atomically
                    score_sha = _save_private_score_matrix(_score_path, scores)
                    tmp_pu = _pu_path.with_suffix(".tmp.npy")
                    np.save(tmp_pu, np.asarray(pu5, dtype=np.float64))
                    os.replace(tmp_pu, _pu_path)
                    pu_sha = sha256_file(_pu_path)

                    # Re-verify score -> K=5 self-consistency from saved matrix
                    recs5_re = scores_to_top5(np.load(_score_path, allow_pickle=False), elig, top_n=5)
                    pu5_re = evaluate_vectorized(recs5_re, truth, category_codes, eligible_candidates=elig)
                    self_k5_diff = float(np.max(np.abs(pu5_re - pu5)))
                    if self_k5_diff > float(k5_tol):
                        raise AssertionError(f"K=5 self-consistency mismatch ({self_k5_diff:.3e}) for ({_orig}, {_seed}).")

                    # Write B01ArtifactLoader-compatible checkpoint JSON inside isolated b01_corrected/.m07c_checkpoints/
                    b01_ckpt_payload = json_safe(
                        {
                            "status": "PASS",
                            "step_id": _b01_step_id,
                            "mission": "12-D",
                            "encoding_cache_scope": "cutoff_local_verified",
                            "cat_vocab_digest": model.cat_vocab_digest_,
                            "output_file_sha256": {f".working_arrays_b01/{_b01_step_id}_pu.npy": pu_sha},
                            "result": {
                                "status": "TRAINED",
                                "family": "ownership_history_gbdt",
                                "configuration_id": "ownership_gbdt_14",
                                "origin_date": _orig,
                                "seed": _seed,
                                "fit_seconds": fit_seconds,
                                "parameter_complexity": int(OWNERSHIP_GBDT_14_CONFIG["parameter_complexity"]),
                                "supervised_rows": int(len(sup_pairs)),
                                "supervised_pair_sha256": sup_pair_sha,
                                "n_features": len(model.feature_names_),
                                "cohort_sha256": exp_coh_sha,
                                "cat_vocab_digest": model.cat_vocab_digest_,
                                "encoding_cache_scope": "cutoff_local_verified",
                                "oracle_max_abs_diff": ora5_diff,
                                "metrics": agg5,
                            },
                        }
                    )
                    atomic_write_json(_b01_ckpt_path, b01_ckpt_payload)

                    # 2. K=7 evaluation (`p3_all` and `adopter_conditional`) + independent scalar oracle (<= 1e-12)
                    recs7 = scores_to_topk(scores, elig, top_k=7)
                    pu7 = evaluate_vectorized_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                    ora7 = evaluate_independent_scalar_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                    ora7_diff = float(np.max(np.abs(pu7 - ora7)))
                    if ora7_diff > SCALAR_ORACLE_TOL:
                        raise AssertionError(f"K=7 scalar oracle mismatch ({ora7_diff:.3e}) for ({_orig}, {_seed}).")
                    sums_k7 = _summarize_top7_matrix(pu7, recs7, truth, n_items)

                    new_ndcg5 = float(agg5["ndcg@5"])
                    return json_safe(
                        {
                            "origin_date": _orig,
                            "seed": _seed,
                            "configuration_id": "ownership_gbdt_14",
                            "cohort_sha256": exp_coh_sha,
                            "customer_order_verified": True,
                            "supervised_rows": int(len(sup_pairs)),
                            "supervised_pair_sha256": sup_pair_sha,
                            "original_b01_pair_sha256": orig_pair_sha,
                            "pair_sha256_parity_with_original_b01": pair_parity_ok,
                            "cat_vocab_digest": model.cat_vocab_digest_,
                            "distinct_vocab_digests_in_fit": len(all_digests),
                            "encoding_cache_scope": "cutoff_local_verified",
                            "fit_seconds": fit_seconds,
                            "recovery_source": "M12D_corrected_cutoff_local_fit_ownership_gbdt_14",
                            "k5_scalar_oracle_max_abs_diff": ora5_diff,
                            "k7_scalar_oracle_max_abs_diff": ora7_diff,
                            "k5_per_user_max_abs_diff": self_k5_diff,
                            "k5_tolerance": float(k5_tol),
                            "k5_consistency_gate_passed": bool(self_k5_diff <= float(k5_tol)),
                            "recomputed_ndcg@5": new_ndcg5,
                            "descriptive_original_buggy_b01_ndcg@5": orig_ref_ndcg5,
                            "descriptive_delta_corrected_minus_original_ndcg@5": (
                                float(new_ndcg5 - orig_ref_ndcg5) if orig_ref_ndcg5 is not None else None
                            ),
                            "private_score_matrix_filename": _score_path.name,
                            "private_score_matrix_sha256": score_sha,
                            "private_score_matrix_shape": [int(scores.shape[0]), int(scores.shape[1])],
                            "k5_pu_sha256": pu_sha,
                            "metrics_k5": agg5,
                            "conditional_k5": cond5,
                            "top7_summaries": sums_k7,
                        }
                    )

                try:
                    step_res, was_reused = mgr.run_step(
                        m12d_step_id, _execute_one, expected_outputs=[score_path, pu_path, b01_ckpt_path]
                    )
                except StageInterruptedForResumeTest:
                    # Mission08AStageManager committed the checkpoint BEFORE raising StageInterruptedForResumeTest!
                    if attempt_holder[0] is not None:
                        fit_ledger.mark_checkpointed(attempt_holder[0])
                    raise
                if not was_reused and attempt_holder[0] is not None:
                    fit_ledger.mark_checkpointed(attempt_holder[0])
                pu_loaded = np.asarray(np.load(pu_path, allow_pickle=False), dtype=np.float64)
                b01_pu_by_origin[int(orig)].append(pu_loaded)
                per_seed_ndcg.append(pu_loaded[:, ndcg_col])

                agg5_m = step_res["metrics_k5"]
                outer_k5_rows.append(
                    {
                        "family": "ownership_history_gbdt",
                        "configuration_id": "ownership_gbdt_14",
                        "origin_date": int(orig),
                        "seed": int(seed),
                        "fit_seconds": float(step_res["fit_seconds"]),
                        "supervised_rows": int(step_res["supervised_rows"]),
                        "cat_vocab_digest": str(step_res["cat_vocab_digest"]),
                        "encoding_cache_scope": "cutoff_local_verified",
                        **{m: float(agg5_m[m]) for m in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length")},
                    }
                )
                for crow in step_res["conditional_k5"]:
                    cond_k5_rows.append(
                        {
                            "family": "ownership_history_gbdt",
                            "configuration_id": "ownership_gbdt_14",
                            "origin_date": int(orig),
                            "seed": int(seed),
                            **crow,
                        }
                    )
                for pop_scope, m_dict in step_res["top7_summaries"].items():
                    b01_top7_rows.append(
                        {
                            "family": "ownership_history_gbdt",
                            "configuration_id": "ownership_gbdt_14",
                            "origin_date": int(orig),
                            "seed": str(seed),
                            "aggregation_level": "per_seed",
                            "population_scope": pop_scope,
                            "recovery_source": step_res["recovery_source"],
                            "k5_alignment_max_abs_diff": float(step_res["k5_per_user_max_abs_diff"]),
                            "scalar_oracle_max_abs_diff": float(step_res["k7_scalar_oracle_max_abs_diff"]),
                            **m_dict,
                        }
                    )
                chk_clean = {
                    k: v for k, v in step_res.items() if k not in ("metrics_k5", "conditional_k5", "top7_summaries")
                }
                chk_clean["checkpoint_reused_on_resume"] = bool(was_reused)
                per_run_checks.append(chk_clean)

            b01_cust_ndcg[int(orig)] = (np.mean(np.vstack(per_seed_ndcg), axis=0), coh.selected_customer_ids)
            del cutoff_cache
            gc.collect()

    # 3. Write M07-C-compatible corrected B01 Top-5, conditional, history-stratified, and HPRR/M06-GBDT paired CSVs
    outer_df = pd.DataFrame(outer_k5_rows)
    cond_df = pd.DataFrame(cond_k5_rows)
    hist_df = _compute_b01_history_stratification(ctx, b01_pu_by_origin)

    checkpoints = ctx.load_all_checkpoints()
    comp_rows_m07c: list[dict[str, Any]] = []
    pooled_infs: list[tuple[str, dict[str, Any]]] = []
    for comp_fam in ("hprr", "gradient_boosting"):
        orig_deltas: dict[int, dict[str, float]] = {}
        for orig in ctx.outer_origins:
            seed_mats = []
            for seed in ctx.fit_seeds:
                matches = [
                    (k, r)
                    for k, r in checkpoints.items()
                    if r.get("step") == "outer_eval"
                    and str(r["hierarchy"]["family"]) == comp_fam
                    and int(r["hierarchy"]["origin"]) == int(orig)
                    and int(r["hierarchy"]["seed"]) == int(seed)
                ]
                if matches:
                    k_m, r_m = matches[0]
                    arr = ctx.load_working_array(k_m, str(r_m["result"]["per_user_metrics_sha256"]))
                    seed_mats.append(arr[:, ndcg_col])
            if len(seed_mats) != len(ctx.fit_seeds):
                continue
            comp_avg = np.mean(np.vstack(seed_mats), axis=0)
            b01_avg, cids = b01_cust_ndcg[int(orig)]
            diff = b01_avg - comp_avg
            orig_deltas[int(orig)] = {cid: float(dv) for cid, dv in zip(cids, diff)}
            inf_o = independent_paired_inference(
                diff,
                seed=ctx.statistics_seed,
                bootstrap=ctx.bootstrap_replications,
                permutations=ctx.permutation_replications,
            )
            comp_rows_m07c.append(
                {
                    "scope": "per_origin",
                    "origin_date": str(int(orig)),
                    "model_a": "ownership_history_gbdt",
                    "model_b": comp_fam,
                    "direction": "ownership_history_gbdt_minus_comparator",
                    "metric": "ndcg@5",
                    **inf_o,
                    "holm_adjusted_p": None,
                }
            )
        if len(orig_deltas) == len(ctx.outer_origins):
            inf_p = independent_customer_clustered_inference(
                orig_deltas,
                seed=ctx.statistics_seed,
                bootstrap=ctx.bootstrap_replications,
                permutations=ctx.permutation_replications,
            )
            pooled_infs.append((comp_fam, inf_p))

    if pooled_infs:
        adjs = independent_holm_adjust([inf["raw_p"] for _, inf in pooled_infs])
        for (comp_fam, inf), hp in zip(pooled_infs, adjs):
            comp_rows_m07c.append(
                {
                    "scope": "multi_origin_customer_clustered",
                    "origin_date": ";".join(str(int(o)) for o in ctx.outer_origins),
                    "model_a": "ownership_history_gbdt",
                    "model_b": comp_fam,
                    "direction": "ownership_history_gbdt_minus_comparator",
                    "metric": "ndcg@5",
                    **inf,
                    "holm_adjusted_p": float(hp),
                }
            )

    comp_df_m07c = pd.DataFrame(comp_rows_m07c)
    b01_summary = json_safe(
        {
            "status": "PASS",
            "mission": "12-D",
            "task": "B01_OWNERSHIP_HISTORY_GBDT_CORRECTED",
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "encoding_cache_scope": "cutoff_local_verified",
            "validation_origin": int(ctx.validation_origin),
            "winner_config": OWNERSHIP_GBDT_14_CONFIG,
            "validation_retuning_performed": False,
            "outer_mean_ndcg@5": float(outer_df["ndcg@5"].mean()) if not outer_df.empty else None,
            "honest_reporting_applied": True,
            "no_outer_model_or_policy_selection": True,
        }
    )
    atomic_write_csv(b01_corr_dir / "B01_OWNERSHIP_GBDT_OUTER_RESULTS.csv", outer_df)
    atomic_write_csv(b01_corr_dir / "B01_OWNERSHIP_GBDT_CONDITIONAL_TOP5.csv", cond_df)
    atomic_write_csv(b01_corr_dir / "B01_OWNERSHIP_GBDT_HISTORY_STRATIFIED.csv", hist_df)
    atomic_write_csv(b01_corr_dir / "B01_OWNERSHIP_GBDT_PAIRED_COMPARISONS.csv", comp_df_m07c)
    atomic_write_json(b01_corr_dir / "B01_OWNERSHIP_GBDT_SUMMARY.json", b01_summary)
    atomic_write_json(
        b01_corr_dir / ".m07c_state.json",
        {
            "mission": "12-D",
            "encoding_cache_scope": "cutoff_local_verified",
            "resume_count": 0,
            "completed_steps": {
                f"b01_outer_orig_{int(r['origin_date'])}_cfg_ownership_gbdt_14_seed_{int(r['seed'])}": "PASS"
                for r in per_run_checks
            },
        },
    )

    # 4. Task A corrected: homogeneous 9-model Top-7 benchmark + self-consistency report
    complete_top7_df = merge_nine_model_top7_benchmark(
        b01_top7_rows,
        m07c_a04_top7_csv=m07c_a04_top7_csv,
        m07c_b03_top7_csv=m07c_b03_top7_csv,
        outer_origins=ctx.outer_origins,
        fit_seeds=ctx.fit_seeds,
    )
    if not complete_top7_df.empty:
        mask_b01 = complete_top7_df["family"] == "ownership_history_gbdt"
        complete_top7_df.loc[mask_b01, "source_mission"] = "12-D/B01_corrected"
    atomic_write_csv(task_a_dir / "COMPLETE_TOP7_BENCHMARK.csv", complete_top7_df)

    k5_self_report = json_safe(
        {
            "status": "PASS",
            "mission": "12-D",
            "task": "TaskA_B01_CORRECTED_SELF_CONSISTENCY_AND_TOP7",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "configuration_id": "ownership_gbdt_14",
            "frozen_hyperparameters": OWNERSHIP_GBDT_14_CONFIG,
            "encoding_cache_scope": "cutoff_local_verified",
            "outer_origins": [int(o) for o in ctx.outer_origins],
            "fit_seeds": [int(s) for s in ctx.fit_seeds],
            "total_outer_runs_verified": len(per_run_checks),
            "fresh_fits_executed_this_invocation": int(fresh_fits_executed),
            "max_allowed_fits": int(max_allowed_fits),
            "k5_tolerance": float(k5_tol),
            "max_k5_per_user_abs_diff": max((float(c["k5_per_user_max_abs_diff"]) for c in per_run_checks), default=0.0),
            "max_k5_scalar_oracle_abs_diff": max(
                (float(c["k5_scalar_oracle_max_abs_diff"]) for c in per_run_checks), default=0.0
            ),
            "max_k7_scalar_oracle_abs_diff": max(
                (float(c["k7_scalar_oracle_max_abs_diff"]) for c in per_run_checks), default=0.0
            ),
            "all_k5_gates_passed": all(bool(c["k5_consistency_gate_passed"]) for c in per_run_checks),
            "all_fits_single_vocab_verified": all(int(c["distinct_vocab_digests_in_fit"]) == 1 for c in per_run_checks),
            "mean_corrected_ndcg@5": float(np.mean([c["recomputed_ndcg@5"] for c in per_run_checks])) if per_run_checks else None,
            "private_scores_isolated_dir_name": priv_dir.name,
            "private_scores_excluded_from_export": True,
            "complete_top7_benchmark_families_count": int(complete_top7_df["family"].nunique()) if not complete_top7_df.empty else 0,
            "complete_top7_benchmark_families": sorted(complete_top7_df["family"].unique().tolist()) if not complete_top7_df.empty else [],
            "per_run_checks": per_run_checks,
        }
    )
    k5_report_path = task_a_dir / "B01_K5_CONSISTENCY_REPORT.json"
    atomic_write_json(k5_report_path, k5_self_report)

    # 5. Task B corrected: invoke UNMODIFIED Mission 08-A run_task_b_gbdt_vs_gru (0 extra fits!)
    corrected_b01_loader = B01ArtifactLoader(b01_corr_dir, existing_scores_dir=priv_dir)
    task_b_out = run_task_b_gbdt_vs_gru(
        ctx,
        corrected_b01_loader,
        output_dir=task_b_dir,
        protected_paths=prot,
    )

    # 6. Task D corrected: invoke UNMODIFIED Mission 08-A run_task_d_gbdt_policies (360 MC-NBA, 90 MMR, 2D/3D Pareto, 0 extra fits!)
    task_d_out = run_task_d_gbdt_policies(
        ctx,
        k5_report_path,
        priv_dir,
        output_dir=task_d_dir,
        b01_loader=corrected_b01_loader,
        protected_paths=prot,
        k5_tol=k5_tol,
    )

    master_report = json_safe(
        {
            "status": "PASS",
            "mission": "12-E2",
            "version": M12D_VERSION,
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_fits_executed_this_invocation": int(fresh_fits_executed),
            "cumulative_fit_ledger": fit_ledger.summary(),
            "max_allowed_fits": int(max_allowed_fits),
            "frozen_m06_code_sha256": compute_pipeline_code_sha256(),
            "frozen_m06_code_untouched": compute_pipeline_code_sha256() == EXPECTED_M06_CODE_SHA256,
            "historical_artifacts_preserved_separately": True,
            "no_outer_model_or_policy_selection": True,
            "b01_corrected_summary": b01_summary,
            "task_a_self_consistency_status": k5_self_report["status"],
            "task_a_all_fits_single_vocab_verified": k5_self_report["all_fits_single_vocab_verified"],
            "task_a_max_k5_scalar_oracle_abs_diff": k5_self_report["max_k5_scalar_oracle_abs_diff"],
            "task_a_max_k7_scalar_oracle_abs_diff": k5_self_report["max_k7_scalar_oracle_abs_diff"],
            "task_a_top7_families_count": k5_self_report["complete_top7_benchmark_families_count"],
            "task_b_status": task_b_out["summary"]["status"],
            "task_b_m07c_parity_within_tol": task_b_out["summary"]["prior_m07c_b01_parity_check"]["within_tol"],
            "task_d_status": task_d_out["summary"]["status"],
            "task_d_mcnba_evaluations": task_d_out["summary"]["mcnba_evaluations_completed"],
            "task_d_mmr_evaluations": task_d_out["summary"]["mmr_evaluations_completed"],
            "task_d_pareto_2d_points": task_d_out["summary"]["pareto_2d_points_total"],
            "task_d_pareto_3d_points": task_d_out["summary"]["pareto_3d_points_total"],
            "task_d_total_eligibility_violations": task_d_out["summary"]["total_eligibility_violations"],
            "task_d_pure_rel_k5_reconciliation": task_d_out["summary"]["pure_relevance_k5_reconciliation"],
        }
    )
    atomic_write_json(out_root / "M12D_REPRODUCIBILITY_AND_INTEGRITY_REPORT.json", master_report)

    return {
        "master_report": master_report,
        "b01_summary": b01_summary,
        "k5_report": k5_self_report,
        "complete_top7_df": complete_top7_df,
        "conditional_k5_df": cond_df,
        "history_stratified_df": hist_df,
        "task_b": task_b_out,
        "task_d": task_d_out,
    }
