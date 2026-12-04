"""LOT B — B03: Minimal targeted regeneration of missing scores with mandatory K=5 consistency gate (Section 16)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import aggregate_metrics, evaluate_vectorized
from digital_4739767_m4.models import AuxiliaryModelCache, HPRRConfig, RevisedHPRRModel
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
)
from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.persistent_cache import PersistentScientificCache
from digital_4739767_m4.pipeline_runner import (
    RuntimeHardwarePolicy,
    instantiate_model_from_config,
    mature_training_origins_for_cutoff,
    scores_to_top5,
)

from .a04_top7_metrics import (
    _summarize_top7_matrix,
    evaluate_independent_scalar_at_k,
    evaluate_vectorized_at_k,
    scores_to_topk,
)
from .common import (
    AlignmentVerificationError,
    Mission07CStageManager,
    PrimaryRunContext,
    atomic_write_csv,
    json_safe,
)


def build_b03_minimal_regeneration_plan(
    ctx: PrimaryRunContext,
    top7_feasibility: dict[str, Any],
    a09_audit_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compute minimal targeted refit plan driven strictly by LOT A unavailability findings."""
    top7_jobs: list[dict[str, Any]] = []
    for fam, info in sorted((top7_feasibility.get("per_family") or {}).items()):
        if not info.get("requires_lot_b_b03_regeneration"):
            continue
        for m in info.get("missing_run_details", []):
            top7_jobs.append(
                {
                    "purpose": "A04_top7_baseline_scores",
                    "family": fam,
                    "configuration_id": info.get("winning_configuration_id"),
                    "origin_date": int(m["origin"]),
                    "seed": int(m["seed"]),
                    "reason": str(m["reason"]),
                }
            )

    a09_jobs: list[dict[str, Any]] = []
    if a09_audit_summary.get("requires_lot_b_b03"):
        for orig in ctx.outer_origins:
            for seed in ctx.fit_seeds:
                a09_jobs.append(
                    {
                        "purpose": "A09_hprr_separated_components",
                        "family": "hprr",
                        "configuration_id": a09_audit_summary.get("winner_configuration_id"),
                        "origin_date": int(orig),
                        "seed": int(seed),
                        "reason": str(a09_audit_summary.get("component_recovery_status")),
                    }
                )

    return json_safe(
        {
            "status": "READY_LOCKED_PENDING_AUTHORIZATION",
            "task": "B03_MINIMAL_TARGETED_REGENERATION_PLAN",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "top7_missing_runs_count": len(top7_jobs),
            "a09_missing_runs_count": len(a09_jobs),
            "total_minimal_refits_needed": len(top7_jobs) + len(a09_jobs),
            "historical_results_overwritten": False,
            "mandatory_k5_consistency_gate": (
                "Regenerated scores may ONLY be used for MAP@7 or A09 blend sensitivity if K=5 per-user "
                "metrics reproduce the original primary_run_opt_b NPY matrix within tolerance (1e-12 deterministic CPU, "
                "documented tolerance for CUDA with full numeric discrepancy logging)."
            ),
            "top7_jobs": top7_jobs,
            "a09_jobs": a09_jobs,
        }
    )


def run_b03_targeted_regeneration(
    ctx: PrimaryRunContext,
    output_dir: Path,
    isolated_cache_dir: Path,
    regeneration_plan: dict[str, Any],
    *,
    protected_paths: list[Path | None] | None = None,
    cpu_k5_tol: float = 1e-12,
    cuda_k5_tol: float = 1e-6,
    interrupt_after_steps: int | None = None,
    emit_terminal_progress: bool = False,
) -> dict[str, Any]:
    """Execute targeted B03 missing-score regeneration with mandatory K=5 consistency gate."""
    if ctx.panel_df is None or ctx.products_df is None:
        raise RuntimeError("B03 requires panel_df and products_df.")

    checkpoints = ctx.load_all_checkpoints()
    winner_cfgs: dict[str, dict[str, Any]] = {}
    outer_ckpts: dict[tuple[str, int, int], tuple[str, dict[str, Any]]] = {}
    for key, rec in checkpoints.items():
        st = rec.get("step")
        hier = rec.get("hierarchy", {})
        if st == "validation_select_winner":
            w = (rec.get("result") or {}).get("winner") or {}
            if "config" in w:
                winner_cfgs[str(hier["family"])] = dict(w["config"])
        elif st == "outer_eval":
            outer_ckpts[(str(hier["family"]), int(hier["origin"]), int(hier["seed"]))] = (key, rec)

    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    runtime = RuntimeHardwarePolicy(
        als_solver_mode=str(rt_hw.get("als_solver_mode", "batched_cpu")),  # type: ignore[arg-type]
        neighbor_backend=str(rt_hw.get("neighbor_backend", "blocked_revised_cpu")),  # type: ignore[arg-type]
        neighbor_dtype=str(rt_hw.get("neighbor_dtype", "float64")),  # type: ignore[arg-type]
        gbdt_backend=str(rt_hw.get("gbdt_backend", "hist_gbdt")),  # type: ignore[arg-type]
        gru_backend=str(rt_hw.get("gru_backend", "auto")),  # type: ignore[arg-type]
        gru_device=str(rt_hw.get("gru_device", "cpu")),  # type: ignore[arg-type]
        gru_min_history_months=int(rt_hw.get("gru_min_history_months", 2)),
        max_positive_pairs=rt_hw.get("max_positive_pairs", 50000),
        negatives_per_positive=int(rt_hw.get("negatives_per_positive", 4)),
    )

    category_codes = pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    n_items = len(ctx.product_ids)

    iso_pcache = PersistentScientificCache(
        isolated_cache_dir,
        max_disk_gib=20.0,
        enabled=True,
        code_signature=ctx.pipeline_code_sha256,
    )
    aux_cache = AuxiliaryModelCache(max_entries=8, persistent_cache=iso_pcache)

    top7_rows: list[dict[str, Any]] = []
    consistency_log: list[dict[str, Any]] = []

    with Mission07CStageManager(
        output_dir,
        stage_name="lot_b_b03_targeted_regeneration",
        protected_paths=protected_paths or [ctx.primary_run_dir, ctx.cache_reader.cache_dir],
        run_fingerprint={"plan_total": regeneration_plan.get("total_minimal_refits_needed", 0)},
        interrupt_after_steps=interrupt_after_steps,
        emit_terminal_progress=emit_terminal_progress,
    ) as mgr:
        for job in regeneration_plan.get("top7_jobs", []):
            fam = str(job["family"])
            orig = int(job["origin_date"])
            seed = int(job["seed"])
            cfg = winner_cfgs[fam]
            step_id = f"b03_top7_{fam}_orig_{orig}_seed_{seed}"

            def _run_job(_f=fam, _c=cfg, _o=orig, _s=seed):
                eval_bundle = ctx.get_bundle(_o)
                eval_outcomes = ctx.get_outcomes(_o)
                coh = ctx.get_cohort(_o)
                exp_sha = ctx.get_expected_cohort_sha256(_o)
                if exp_sha is not None and coh.cohort_sha256 != exp_sha:
                    raise AlignmentVerificationError(f"B03 cohort_sha256 mismatch at {_o}.")
                c_idx = coh.selected_user_indices
                elig = eval_bundle.eligible_candidates[c_idx]
                truth = eval_outcomes.corrected_targets[c_idx]

                model = instantiate_model_from_config(_f, _c, seed=_s, runtime=runtime, is_validation_stage=False)
                t0 = time.perf_counter()
                if _f in ("global_popularity", "segment_popularity", "item_cf", "cluster_item_cf", "implicit_als"):
                    model.fit(eval_bundle)
                    scores = model.score_batch(c_idx)
                elif _f in ("hprr", "gradient_boosting"):
                    mature = mature_training_origins_for_cutoff(panel_dates, _o, ctx.horizon_months)
                    origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
                    sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature)}
                    ns_cfg = NegativeSamplingConfig(
                        mode="corrected_temporal",
                        negatives_per_positive=runtime.negatives_per_positive,
                        replace=False,
                        distribution="uniform",
                        max_positive_pairs=runtime.max_positive_pairs,
                        exclude_censored_horizons=True,
                        require_exact_origin_snapshot=True,
                        weighting="unit",
                        random_state=int(_s),
                    )
                    sup_pairs, _ = sample_multi_origin_corrected_temporal(origin_pairs, ns_cfg, fit_cutoff_date=_o)
                    if _f == "hprr":
                        model.fit(eval_bundle, supervised_pairs=sup_pairs, supervised_bundles=sup_bundles, strict_corrected_mode=True, aux_cache=aux_cache)
                    else:
                        aux_cfg = HPRRConfig(
                            neighbor_backend=runtime.neighbor_backend,
                            neighbor_dtype=runtime.neighbor_dtype,
                            als_solver_mode=runtime.als_solver_mode,
                            random_state=int(_s),
                        )
                        model.fit(eval_bundle, supervised_pairs=sup_pairs, supervised_bundles=sup_bundles, hprr_aux_config=aux_cfg, aux_cache=aux_cache, strict_corrected_mode=True)
                    scores = model.score_batch(c_idx)
                elif _f == "sequential_gru":
                    mature = mature_training_origins_for_cutoff(panel_dates, _o, ctx.horizon_months)
                    train_origins = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
                    model.fit(eval_bundle, train_origins)
                    scores, _ = model.score_batch(c_idx)
                else:
                    raise ValueError(f"Unknown family: {_f}")
                fit_sec = round(time.perf_counter() - t0, 4)

                # Mandatory K=5 consistency gate against original primary_run_opt_b!
                orig_key, orig_rec = outer_ckpts[(_f, _o, _s)]
                orig_pu = ctx.load_working_array(orig_key, str(orig_rec["result"]["per_user_metrics_sha256"]))
                recs5 = scores_to_top5(scores, elig, top_n=5)
                regen_pu5 = evaluate_vectorized(recs5, truth, category_codes, eligible_candidates=elig)
                per_user_max_diff = float(np.max(np.abs(regen_pu5 - orig_pu)))
                agg_max_diff = float(np.max(np.abs(regen_pu5.mean(axis=0) - orig_pu.mean(axis=0))))

                uses_cuda = (_f == "implicit_als" and runtime.als_solver_mode == "batched_cuda") or (
                    _f == "sequential_gru" and runtime.gru_device == "cuda"
                )
                tol = float(cuda_k5_tol if uses_cuda else cpu_k5_tol)
                passed_gate = per_user_max_diff <= tol

                # Compute K=7 metrics only if consistency gate passes
                sums_k7 = None
                odiff7 = None
                if passed_gate:
                    recs7 = scores_to_topk(scores, elig, top_k=7)
                    pu7 = evaluate_vectorized_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                    ora7 = evaluate_independent_scalar_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                    odiff7 = float(np.max(np.abs(pu7 - ora7)))
                    if odiff7 > 1e-12:
                        raise AssertionError(f"B03 K=7 scalar oracle mismatch ({odiff7:.3e}).")
                    sums_k7 = _summarize_top7_matrix(pu7, recs7, truth, n_items)

                return {
                    "family": _f,
                    "configuration_id": str(_c["configuration_id"]),
                    "origin_date": _o,
                    "seed": _s,
                    "fit_seconds": fit_sec,
                    "k5_per_user_max_abs_diff": per_user_max_diff,
                    "k5_aggregate_max_abs_diff": agg_max_diff,
                    "k5_tolerance_used": tol,
                    "k5_consistency_gate_passed": passed_gate,
                    "k7_scalar_oracle_max_abs_diff": odiff7,
                    "top7_summaries": sums_k7,
                }

            res = mgr.run_step(step_id, _run_job)
            consistency_log.append({k: v for k, v in res.items() if k != "top7_summaries"})
            if res["k5_consistency_gate_passed"] and res["top7_summaries"] is not None:
                for pop_scope, m_dict in res["top7_summaries"].items():
                    top7_rows.append(
                        {
                            "family": res["family"],
                            "configuration_id": res["configuration_id"],
                            "origin_date": res["origin_date"],
                            "seed": str(res["seed"]),
                            "aggregation_level": "per_seed",
                            "population_scope": pop_scope,
                            "recovery_source": "B03_targeted_regeneration_k5_verified",
                            "k5_alignment_max_abs_diff": res["k5_per_user_max_abs_diff"],
                            "scalar_oracle_max_abs_diff": res["k7_scalar_oracle_max_abs_diff"],
                            **m_dict,
                        }
                    )

        # Optional A09 HPRR separated-component regeneration (ONLY if LOT A could not recover S_aux/S_log from cache)
        blend_b03_rows: list[dict[str, Any]] = []
        ab_ckpts = {
            (str(r["hierarchy"]["config_id"]), int(r["hierarchy"]["origin"]), int(r["hierarchy"]["seed"])): (k, r)
            for k, r in checkpoints.items()
            if r.get("step") == "hprr_ablation"
        }
        for job in regeneration_plan.get("a09_jobs", []):
            orig = int(job["origin_date"])
            seed = int(job["seed"])
            w_hprr = winner_cfgs["hprr"]
            step_id = f"b03_a09_hprr_orig_{orig}_seed_{seed}"

            def _run_a09_job(_o=orig, _s=seed, _w=w_hprr):
                eval_bundle = ctx.get_bundle(_o)
                eval_outcomes = ctx.get_outcomes(_o)
                coh = ctx.get_cohort(_o)
                c_idx = coh.selected_user_indices
                elig = eval_bundle.eligible_candidates[c_idx]
                truth = eval_outcomes.corrected_targets[c_idx]
                uncensored = eval_outcomes.uncensored_mask[c_idx]

                mature = mature_training_origins_for_cutoff(panel_dates, _o, ctx.horizon_months)
                origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
                sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature)}
                ns_cfg = NegativeSamplingConfig(
                    mode="corrected_temporal",
                    negatives_per_positive=runtime.negatives_per_positive,
                    replace=False,
                    distribution="uniform",
                    max_positive_pairs=runtime.max_positive_pairs,
                    exclude_censored_horizons=True,
                    require_exact_origin_snapshot=True,
                    weighting="unit",
                    random_state=int(_s),
                )
                sup_pairs, _ = sample_multi_origin_corrected_temporal(origin_pairs, ns_cfg, fit_cutoff_date=_o)

                base_hcfg = HPRRConfig(
                    mode="logistic_only",
                    logistic_C=float(_w["logistic_C"]),
                    class_weight=_w["class_weight"],
                    neighbors=int(_w["neighbors"]),
                    auxiliary_weight=0.0,
                    neighbor_backend=runtime.neighbor_backend,
                    neighbor_dtype=runtime.neighbor_dtype,
                    als_solver_mode=runtime.als_solver_mode,
                    random_state=int(_s),
                )
                m_log = RevisedHPRRModel(base_hcfg).fit(
                    eval_bundle,
                    supervised_pairs=sup_pairs,
                    supervised_bundles=sup_bundles,
                    strict_corrected_mode=True,
                    aux_cache=aux_cache,
                )
                s_log = m_log.score_batch(c_idx)
                m_aux = RevisedHPRRModel(
                    HPRRConfig(
                        mode="auxiliary_only",
                        neighbors=int(_w["neighbors"]),
                        neighbor_backend=runtime.neighbor_backend,
                        neighbor_dtype=runtime.neighbor_dtype,
                        als_solver_mode=runtime.als_solver_mode,
                        random_state=int(_s),
                    )
                ).fit(eval_bundle, aux_cache=aux_cache)
                s_aux = m_aux.score_batch(c_idx)

                # Mandatory K=5 consistency gate against original primary_run_opt_b HPRR outer & auxiliary_only!
                orig_aw = float(_w["auxiliary_weight"])
                s_orig_recomp = s_log if orig_aw == 0.0 else ((1.0 - orig_aw) * s_log + orig_aw * s_aux)
                orig_key, orig_rec = outer_ckpts[("hprr", _o, _s)]
                orig_pu = ctx.load_working_array(orig_key, str(orig_rec["result"]["per_user_metrics_sha256"]))
                regen_pu = evaluate_vectorized(scores_to_top5(s_orig_recomp, elig, top_n=5), truth, category_codes, eligible_candidates=elig)
                k5_diff = float(np.max(np.abs(regen_pu - orig_pu)))
                aux_diff = 0.0
                if ("auxiliary_only", _o, _s) in ab_ckpts:
                    ak, arec = ab_ckpts[("auxiliary_only", _o, _s)]
                    orig_aux_pu = ctx.load_working_array(ak, str(arec["result"]["per_user_metrics_sha256"]))
                    regen_aux_pu = evaluate_vectorized(scores_to_top5(s_aux, elig, top_n=5), truth, category_codes, eligible_candidates=elig)
                    aux_diff = float(np.max(np.abs(regen_aux_pu - orig_aux_pu)))
                max_diff = max(k5_diff, aux_diff)
                tol = float(cuda_k5_tol if runtime.als_solver_mode == "batched_cuda" else cpu_k5_tol)
                passed_gate = max_diff <= tol

                weight_results = []
                if passed_gate:
                    for w in (0.0, 0.1, 0.2, 0.5, 1.0):
                        bl = s_log if w == 0.0 else (s_aux if w == 1.0 else (1.0 - w) * s_log + w * s_aux)
                        recs = scores_to_top5(bl, elig, top_n=5)
                        pu_w = evaluate_vectorized(recs, truth, category_codes, eligible_candidates=elig)
                        agg_w = aggregate_metrics(pu_w, recs, n_items, eligible_candidates=elig, uncensored_mask=uncensored)
                        weight_results.append(
                            {
                                "analysis_role": "outer_sensitivity_b03_k5_verified",
                                "origin_date": _o,
                                "seed": _s,
                                "base_configuration_id": str(_w["configuration_id"]),
                                "auxiliary_weight": float(w),
                                "ndcg@5": float(agg_w["ndcg@5"]),
                                "map@5": float(agg_w["map@5"]),
                                "precision@5": float(agg_w["precision@5"]),
                                "recall@5": float(agg_w["recall@5"]),
                                "hitrate@5": float(agg_w["hitrate@5"]),
                                "ncv@5": float(agg_w["ncv@5"]),
                                "coverage": float(agg_w["coverage"]),
                            }
                        )
                return {
                    "family": "hprr_a09_components",
                    "configuration_id": str(_w["configuration_id"]),
                    "origin_date": _o,
                    "seed": _s,
                    "k5_per_user_max_abs_diff": max_diff,
                    "k5_tolerance_used": tol,
                    "k5_consistency_gate_passed": passed_gate,
                    "weight_results": weight_results,
                }

            ares = mgr.run_step(step_id, _run_a09_job)
            consistency_log.append({k: v for k, v in ares.items() if k != "weight_results"})
            if ares["k5_consistency_gate_passed"]:
                blend_b03_rows.extend(ares["weight_results"])

    top7_b03_df = pd.DataFrame(top7_rows)
    blend_b03_df = pd.DataFrame(blend_b03_rows)
    report = json_safe(
        {
            "status": "PASS" if all(c["k5_consistency_gate_passed"] for c in consistency_log) else "PARTIAL_OR_GATE_FAILED",
            "task": "B03_TARGETED_REGENERATION",
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "jobs_executed": len(consistency_log),
            "jobs_passed_k5_gate": sum(1 for c in consistency_log if c["k5_consistency_gate_passed"]),
            "jobs_failed_k5_gate": sum(1 for c in consistency_log if not c["k5_consistency_gate_passed"]),
            "historical_primary_run_unmodified": True,
            "consistency_details": consistency_log,
        }
    )
    out_p = Path(output_dir)
    atomic_write_csv(out_p / "B03_REGENERATED_TOP7_METRICS.csv", top7_b03_df)
    if not blend_b03_df.empty:
        atomic_write_csv(out_p / "B03_REGENERATED_HPRR_BLEND_SENSITIVITY.csv", blend_b03_df)
    atomic_write_json(out_p / "B03_CONSISTENCY_REPORT.json", report)
    return {"report": report, "top7_df": top7_b03_df, "blend_df": blend_b03_df}
