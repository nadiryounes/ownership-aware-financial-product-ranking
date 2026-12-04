"""LOT A — A01: Independent artifact inventory, SHA-256 verification, and cohort/row alignment proof (Section 5)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS, evaluate_vectorized
from digital_4739767_m4.orchestrator import atomic_write_json, sha256_file
from digital_4739767_m4.pipeline_runner import scores_to_top5

from .common import (
    EXPECTED_M06_AGGREGATE_SHA256,
    EXPECTED_M06_CHECKPOINT_COUNT,
    EXPECTED_M06_CODE_SHA256,
    EXPECTED_M06_NPY_COUNT,
    EXPECTED_M06_RUN_ID,
    EXPECTED_M06_VERSION,
    PrimaryRunContext,
    json_safe,
)


def run_a01_integrity_audit(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    strict_enset_expectations: bool = False,
    verify_cache_hashes: bool = False,
    alignment_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify checkpoints, 225 NPY arrays, run fingerprints, P3 cohort hashes, and row-level alignment.

    Never assumes two arrays are aligned merely because they have the same row count:
    proves exact alignment via cohort_sha256, per-user metric reproduction against checkpoints,
    and score-to-metric K=5 recomputation for all HPRR score matrices.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []

    run_cfg = ctx.run_config
    state = ctx.checkpoint_state
    agg = ctx.aggregate_export

    # 1. Version, run_id, code SHA-256, aggregate SHA-256
    run_identity = {
        "run_id": run_cfg.get("run_id"),
        "pipeline_version": run_cfg.get("pipeline_version"),
        "pipeline_code_sha256": run_cfg.get("pipeline_code_sha256"),
        "search_plan_sha256": run_cfg.get("search_plan_sha256"),
        "aggregate_outputs_sha256": ctx.aggregate_sha256,
        "scientific_status": agg.get("scientific_status"),
        "technical_status": agg.get("technical_status"),
        "overall_status": agg.get("status"),
        "tie_break_policy": ctx.tie_break_policy,
    }
    if strict_enset_expectations:
        if run_identity["run_id"] != EXPECTED_M06_RUN_ID:
            errors.append({"check": "run_id", "expected": EXPECTED_M06_RUN_ID, "actual": run_identity["run_id"]})
        if run_identity["pipeline_version"] != EXPECTED_M06_VERSION:
            errors.append({"check": "pipeline_version", "expected": EXPECTED_M06_VERSION, "actual": run_identity["pipeline_version"]})
        if run_identity["pipeline_code_sha256"] != EXPECTED_M06_CODE_SHA256:
            errors.append({"check": "pipeline_code_sha256", "expected": EXPECTED_M06_CODE_SHA256, "actual": run_identity["pipeline_code_sha256"]})
        if run_identity["aggregate_outputs_sha256"] != EXPECTED_M06_AGGREGATE_SHA256:
            errors.append({"check": "aggregate_sha256", "expected": EXPECTED_M06_AGGREGATE_SHA256, "actual": run_identity["aggregate_outputs_sha256"]})

    if agg.get("scientific_status") != "COMPLETED" or agg.get("technical_status") != "PASS":
        errors.append(
            {
                "check": "aggregate_status",
                "scientific_status": agg.get("scientific_status"),
                "technical_status": agg.get("technical_status"),
            }
        )

    # 2. Checkpoint verification
    completed_map = state.get("completed_steps", {})
    ckpt_files = sorted(ctx.checkpoints_dir.glob("*.json"))
    ckpt_stems = {p.stem for p in ckpt_files}
    state_keys = set(completed_map.keys())
    missing_ckpt_files = sorted(state_keys - ckpt_stems)
    unlisted_ckpt_files = sorted(ckpt_stems - state_keys)
    if missing_ckpt_files:
        errors.append({"check": "missing_checkpoint_files", "count": len(missing_ckpt_files), "sample": missing_ckpt_files[:10]})
    if unlisted_ckpt_files:
        errors.append({"check": "unlisted_checkpoint_files", "count": len(unlisted_ckpt_files), "sample": unlisted_ckpt_files[:10]})

    if strict_enset_expectations and len(ckpt_files) != EXPECTED_M06_CHECKPOINT_COUNT:
        errors.append({"check": "checkpoint_count", "expected": EXPECTED_M06_CHECKPOINT_COUNT, "actual": len(ckpt_files)})

    checkpoints = ctx.load_all_checkpoints()
    step_counts: dict[str, int] = {}
    migrated_count = 0
    bad_ckpts: list[dict[str, Any]] = []
    expected_npy_refs: dict[str, dict[str, Any]] = {}

    cfg_sha = state.get("config_sha256")
    code_sha = run_cfg.get("pipeline_code_sha256")

    for key, rec in sorted(checkpoints.items()):
        st = str(rec.get("step", "UNKNOWN"))
        step_counts[st] = step_counts.get(st, 0) + 1
        if rec.get("provenance_type", "NATIVE") != "NATIVE":
            migrated_count += 1
        if rec.get("status") != "PASS":
            bad_ckpts.append({"key": key, "reason": f"status={rec.get('status')}"})
        if rec.get("config_sha256") != cfg_sha:
            bad_ckpts.append({"key": key, "reason": "config_sha256_mismatch"})
        if rec.get("pipeline_code_sha256") != code_sha:
            bad_ckpts.append({"key": key, "reason": "pipeline_code_sha256_mismatch"})

        res = rec.get("result", {})
        if isinstance(res, dict):
            if "per_user_metrics_sha256" in res:
                expected_npy_refs[key] = {
                    "kind": "outer_per_user" if st == "outer_eval" else "ablation_per_user",
                    "step": st,
                    "checkpoint_key": key,
                    "origin": rec.get("hierarchy", {}).get("origin"),
                    "family": rec.get("hierarchy", {}).get("family"),
                    "config_id": rec.get("hierarchy", {}).get("config_id"),
                    "seed": rec.get("hierarchy", {}).get("seed"),
                    "expected_sha256": str(res["per_user_metrics_sha256"]),
                    "expected_metrics": res.get("metrics", {}),
                    "checkpoint_cohort_sha256": res.get("cohort_sha256"),
                }
            if "hprr_scores_sha256" in res:
                score_key = f"{key}__scores"
                expected_npy_refs[score_key] = {
                    "kind": "hprr_scores",
                    "step": st,
                    "checkpoint_key": key,
                    "origin": rec.get("hierarchy", {}).get("origin"),
                    "family": rec.get("hierarchy", {}).get("family"),
                    "config_id": rec.get("hierarchy", {}).get("config_id"),
                    "seed": rec.get("hierarchy", {}).get("seed"),
                    "expected_sha256": str(res["hprr_scores_sha256"]),
                    "paired_per_user_key": key,
                    "checkpoint_cohort_sha256": res.get("cohort_sha256"),
                }

    if bad_ckpts:
        errors.append({"check": "invalid_checkpoints", "count": len(bad_ckpts), "sample": bad_ckpts[:10]})
    if strict_enset_expectations and migrated_count != 0:
        errors.append({"check": "migrated_checkpoints", "expected": 0, "actual": migrated_count})

    # 3. Reconstruct cohorts from authorized panel / cache & verify cohort_sha256
    cohort_checks: dict[str, Any] = {}
    reconstructed_cohorts: dict[int, Any] = {}
    can_reconstruct_panel = (ctx.panel_df is not None) or ctx.cache_reader.available
    origins_to_check = [ctx.validation_origin, *ctx.outer_origins]

    if can_reconstruct_panel:
        for orig in origins_to_check:
            try:
                coh = ctx.get_cohort(orig)
                reconstructed_cohorts[orig] = coh
                exp_sha = ctx.get_expected_cohort_sha256(orig)
                matches = (exp_sha is not None) and (coh.cohort_sha256 == exp_sha)
                cohort_checks[str(orig)] = {
                    "status": "PASS" if matches else "FAIL",
                    "selected_users": int(len(coh.selected_user_indices)),
                    "eligible_population_size": int(coh.eligible_population_size),
                    "reconstructed_cohort_sha256": coh.cohort_sha256,
                    "historical_cohort_sha256": exp_sha,
                    "exact_match": bool(matches),
                }
                if not matches:
                    errors.append(
                        {
                            "check": "cohort_sha256_mismatch",
                            "origin": orig,
                            "expected": exp_sha,
                            "actual": coh.cohort_sha256,
                        }
                    )
            except Exception as exc:
                cohort_checks[str(orig)] = {"status": "ERROR", "reason": f"{type(exc).__name__}:{exc}"}
                errors.append({"check": "cohort_reconstruction_error", "origin": orig, "reason": str(exc)})
    else:
        warnings.append("Panel/cache not supplied; cohort reconstruction skipped and alignment cannot be proven.")
        errors.append({"check": "cohort_reconstruction_unavailable", "reason": "Neither panel_df nor readable cache supplied."})

    # 4. Verify all NPY files: SHA-256, shape, dtype, finiteness, and exact row-level alignment
    disk_npys = sorted(ctx.working_arrays_dir.glob("*.npy")) if ctx.working_arrays_dir.is_dir() else []
    disk_npy_stems = {p.stem for p in disk_npys}
    ref_keys = set(expected_npy_refs.keys())
    missing_npys = sorted(ref_keys - disk_npy_stems)
    orphan_npys = sorted(disk_npy_stems - ref_keys)
    if missing_npys:
        errors.append({"check": "missing_npy_files", "count": len(missing_npys), "sample": missing_npys[:10]})
    if orphan_npys:
        errors.append({"check": "orphan_npy_files", "count": len(orphan_npys), "sample": orphan_npys[:10]})
    if strict_enset_expectations and len(disk_npys) != EXPECTED_M06_NPY_COUNT:
        errors.append({"check": "npy_count", "expected": EXPECTED_M06_NPY_COUNT, "actual": len(disk_npys)})

    npy_counts_by_kind = {"outer_per_user": 0, "ablation_per_user": 0, "hprr_scores": 0}
    valid_sha_count = 0
    metric_repro_max_diff = 0.0
    score_alignment_max_diff = 0.0
    npy_failures: list[dict[str, Any]] = []
    aligned_artifacts: dict[str, bool] = {}

    category_codes = (
        pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
        if ctx.products_df is not None
        else None
    )

    loaded_per_user: dict[str, np.ndarray] = {}

    # First pass: validate per-user metric matrices
    for npy_key, meta in sorted(expected_npy_refs.items()):
        if meta["kind"] == "hprr_scores":
            continue
        npy_counts_by_kind[meta["kind"]] += 1
        path = ctx.working_arrays_dir / f"{npy_key}.npy"
        if not path.is_file():
            aligned_artifacts[npy_key] = False
            continue
        actual_sha = sha256_file(path)
        if actual_sha != meta["expected_sha256"]:
            npy_failures.append({"key": npy_key, "reason": "sha256_mismatch"})
            aligned_artifacts[npy_key] = False
            continue
        valid_sha_count += 1
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as exc:
            npy_failures.append({"key": npy_key, "reason": f"load_error:{exc}"})
            aligned_artifacts[npy_key] = False
            continue

        orig = int(meta["origin"])
        coh = reconstructed_cohorts.get(orig)
        expected_rows = int(len(coh.selected_user_indices)) if coh is not None else None
        expected_cols = len(RELEVANCE_AND_VARIETY_METRICS)

        if arr.dtype != np.float64:
            npy_failures.append({"key": npy_key, "reason": f"dtype={arr.dtype},expected=float64"})
            aligned_artifacts[npy_key] = False
            continue
        if arr.ndim != 2 or arr.shape[1] != expected_cols or (expected_rows is not None and arr.shape[0] != expected_rows):
            npy_failures.append({"key": npy_key, "reason": f"shape={arr.shape},expected=({expected_rows},{expected_cols})"})
            aligned_artifacts[npy_key] = False
            continue
        if not np.isfinite(arr).all():
            npy_failures.append({"key": npy_key, "reason": "non_finite_values"})
            aligned_artifacts[npy_key] = False
            continue
        if coh is not None and meta["checkpoint_cohort_sha256"] is not None:
            if str(meta["checkpoint_cohort_sha256"]) != coh.cohort_sha256:
                npy_failures.append({"key": npy_key, "reason": "checkpoint_cohort_sha256_mismatch"})
                aligned_artifacts[npy_key] = False
                continue

        # Cross-check column means against checkpoint metrics
        exp_m = meta["expected_metrics"]
        max_m_diff = 0.0
        for col_i, m_name in enumerate(RELEVANCE_AND_VARIETY_METRICS):
            if m_name in exp_m:
                diff = abs(float(arr[:, col_i].mean()) - float(exp_m[m_name]))
                max_m_diff = max(max_m_diff, diff)
        metric_repro_max_diff = max(metric_repro_max_diff, max_m_diff)
        if max_m_diff > alignment_tol:
            npy_failures.append({"key": npy_key, "reason": f"metric_mean_mismatch:{max_m_diff:.3e}"})
            aligned_artifacts[npy_key] = False
            continue

        aligned_artifacts[npy_key] = (coh is not None and cohort_checks.get(str(orig), {}).get("exact_match", False))
        loaded_per_user[npy_key] = arr

    # Second pass: validate HPRR score matrices AND prove exact row-level customer alignment!
    for npy_key, meta in sorted(expected_npy_refs.items()):
        if meta["kind"] != "hprr_scores":
            continue
        npy_counts_by_kind["hprr_scores"] += 1
        path = ctx.working_arrays_dir / f"{npy_key}.npy"
        if not path.is_file():
            aligned_artifacts[npy_key] = False
            continue
        actual_sha = sha256_file(path)
        if actual_sha != meta["expected_sha256"]:
            npy_failures.append({"key": npy_key, "reason": "sha256_mismatch"})
            aligned_artifacts[npy_key] = False
            continue
        valid_sha_count += 1
        try:
            scores = np.load(path, allow_pickle=False)
        except Exception as exc:
            npy_failures.append({"key": npy_key, "reason": f"load_error:{exc}"})
            aligned_artifacts[npy_key] = False
            continue

        orig = int(meta["origin"])
        coh = reconstructed_cohorts.get(orig)
        expected_rows = int(len(coh.selected_user_indices)) if coh is not None else None
        expected_cols = len(ctx.product_ids)

        if scores.dtype != np.float64:
            npy_failures.append({"key": npy_key, "reason": f"dtype={scores.dtype},expected=float64"})
            aligned_artifacts[npy_key] = False
            continue
        if scores.ndim != 2 or scores.shape[1] != expected_cols or (expected_rows is not None and scores.shape[0] != expected_rows):
            npy_failures.append({"key": npy_key, "reason": f"shape={scores.shape},expected=({expected_rows},{expected_cols})"})
            aligned_artifacts[npy_key] = False
            continue
        if not np.isfinite(scores).all():
            npy_failures.append({"key": npy_key, "reason": "non_finite_values"})
            aligned_artifacts[npy_key] = False
            continue

        # Prove row-by-row alignment with cohort + outcomes (detects even row permutations!)
        paired_pu = loaded_per_user.get(meta["paired_per_user_key"])
        if coh is not None and paired_pu is not None and category_codes is not None:
            bundle = ctx.get_bundle(orig)
            outcomes = ctx.get_outcomes(orig)
            c_idx = coh.selected_user_indices
            elig = bundle.eligible_candidates[c_idx]
            truth = outcomes.corrected_targets[c_idx]
            recs = scores_to_top5(scores, elig, top_n=5)
            recomputed_pu = evaluate_vectorized(recs, truth, category_codes, eligible_candidates=elig)
            row_diff = float(np.max(np.abs(recomputed_pu - paired_pu)))
            score_alignment_max_diff = max(score_alignment_max_diff, row_diff)
            if row_diff > alignment_tol:
                npy_failures.append({"key": npy_key, "reason": f"row_level_score_to_metric_alignment_failed:{row_diff:.3e}"})
                aligned_artifacts[npy_key] = False
                continue
            aligned_artifacts[npy_key] = True
        else:
            npy_failures.append({"key": npy_key, "reason": "cannot_prove_row_alignment_missing_bundle_or_products"})
            aligned_artifacts[npy_key] = False

    if npy_failures:
        errors.append({"check": "npy_integrity_or_alignment_failures", "count": len(npy_failures), "details": npy_failures[:25]})

    all_aligned = bool(aligned_artifacts) and all(aligned_artifacts.values()) and not errors

    cache_inventory = ctx.cache_reader.inspect_namespaces(verify_hashes=verify_cache_hashes)

    report = json_safe(
        {
            "status": "PASS" if (not errors and all_aligned) else "FAIL",
            "task": "A01_ARTIFACT_INVENTORY_AND_INTEGRITY",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "strict_enset_expectations": bool(strict_enset_expectations),
            "run_identity": run_identity,
            "checkpoints": {
                "total_files": len(ckpt_files),
                "completed_in_state": len(state_keys),
                "migrated_count": migrated_count,
                "step_counts": step_counts,
                "missing_files_count": len(missing_ckpt_files),
                "unlisted_files_count": len(unlisted_ckpt_files),
            },
            "working_arrays": {
                "total_disk_npy": len(disk_npys),
                "total_referenced_npy": len(expected_npy_refs),
                "counts_by_kind": npy_counts_by_kind,
                "valid_sha256_count": valid_sha_count,
                "missing_npy_count": len(missing_npys),
                "orphan_npy_count": len(orphan_npys),
                "metric_repro_max_abs_diff": metric_repro_max_diff,
                "hprr_score_row_alignment_max_abs_diff": score_alignment_max_diff,
                "all_artifacts_alignment_proven": all_aligned,
            },
            "cohort_reconstruction_checks": cohort_checks,
            "persistent_cache_readonly_inventory": cache_inventory,
            "errors": errors,
            "warnings": warnings,
        }
    )

    if output_dir is not None:
        out_p = Path(output_dir) / "ARTIFACT_INTEGRITY_REPORT.json"
        atomic_write_json(out_p, report)
    return report
