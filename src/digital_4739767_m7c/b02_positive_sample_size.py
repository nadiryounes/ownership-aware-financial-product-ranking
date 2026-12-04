"""LOT B — B02: Positive sample size sensitivity feasibility estimator, deduplication, and locked runner (Section 15)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import (
    RELEVANCE_AND_VARIETY_METRICS,
    aggregate_metrics,
    evaluate_independent_scalar,
    evaluate_vectorized,
)
from digital_4739767_m4.models import AuxiliaryModelCache, HPRRConfig, RevisedHPRRModel
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
)
from digital_4739767_m4.orchestrator import atomic_write_json, collect_resource_snapshot
from digital_4739767_m4.persistent_cache import PersistentScientificCache
from digital_4739767_m4.pipeline_runner import mature_training_origins_for_cutoff, scores_to_top5

from .common import (
    Mission07CStageManager,
    PrimaryRunContext,
    atomic_write_csv,
    json_safe,
)

DEFAULT_B02_POSITIVE_CAPS: tuple[int | None, ...] = (25000, 50000, 100000, None)


def _cap_label(cap: int | None) -> str:
    return "all" if cap is None else str(int(cap))


def estimate_b02_positive_sample_feasibility(
    ctx: PrimaryRunContext,
    output_path: Path | None = None,
    *,
    caps: tuple[int | None, ...] = DEFAULT_B02_POSITIVE_CAPS,
    negatives_per_positive: int = 4,
    bytes_per_feature_row_estimate: int = 256,
) -> dict[str, Any]:
    """Read-only feasibility & deduplication audit for positive sample size sensitivity (25k, 50k, 100k, all)."""
    if ctx.panel_df is None and not ctx.cache_reader.available:
        raise RuntimeError("B02 feasibility requires panel_df or readable primary cache.")

    panel_dates = (
        sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
        if ctx.panel_df is not None
        else [
            20150128, 20150228, 20150328, 20150428, 20150528, 20150628,
            20150728, 20150828, 20150928, 20151028, 20151128, 20151228,
            20160128, 20160228, 20160328, 20160428, 20160528,
        ]
    )

    # Locate primary run HPRR outer checkpoints for 50_000 reuse compatibility check
    checkpoints = ctx.load_all_checkpoints()
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    primary_max_pos = rt_hw.get("max_positive_pairs", 50000)
    primary_neg_ratio = int(rt_hw.get("negatives_per_positive", 4))

    hprr_outer_pair_hashes: dict[tuple[int, int], str] = {}
    for _, rec in checkpoints.items():
        if rec.get("step") == "outer_eval" and str(rec["hierarchy"].get("family")) == "hprr":
            res = rec.get("result", {})
            if res.get("status") == "TRAINED" and "supervised_pair_sha256" in res:
                hprr_outer_pair_hashes[(int(rec["hierarchy"]["origin"]), int(rec["hierarchy"]["seed"]))] = str(
                    res["supervised_pair_sha256"]
                )

    per_origin_report: dict[str, Any] = {}
    total_fresh_fits_needed = 0
    total_reused_from_primary = 0
    total_deduplicated_skips = 0
    peak_est_ram_mib = 0.0

    for orig in ctx.outer_origins:
        mature = mature_training_origins_for_cutoff(panel_dates, orig, ctx.horizon_months)
        avail_per_mature: dict[int, int] = {}
        for mo in mature:
            b = ctx.get_bundle(mo)
            o = ctx.get_outcomes(mo)
            valid_users = b.exact_snapshot_mask & (~o.censored_mask)
            valid_pos = (o.raw_acquisitions & b.eligible_candidates) & valid_users[:, None]
            avail_per_mature[mo] = int(valid_pos.sum())

        total_avail = int(sum(avail_per_mature.values()))
        n_m = len(mature)

        # Evaluate each cap and detect exact dataset equivalence (deduplication!)
        seen_signatures: dict[tuple[int, ...], str] = {}
        cap_details: list[dict[str, Any]] = []
        for cap in caps:
            lbl = _cap_label(cap)
            per_orig_cap = max(1, int(cap) // n_m) if (cap is not None and n_m > 0) else None
            eff_per_m = tuple(
                min(avail_per_mature[mo], per_orig_cap) if per_orig_cap is not None else avail_per_mature[mo]
                for mo in mature
            )
            eff_pos = int(sum(eff_per_m))
            est_rows = eff_pos * (1 + int(negatives_per_positive))
            est_ram_mib = round((est_rows * bytes_per_feature_row_estimate) / (1024 ** 2), 2)
            peak_est_ram_mib = max(peak_est_ram_mib, est_ram_mib)

            # Determine action: REUSE_PRIMARY, SKIP_DUPLICATE, or TRAIN_FRESH
            reusable_primary = (
                cap is not None
                and primary_max_pos is not None
                and int(cap) == int(primary_max_pos)
                and int(negatives_per_positive) == primary_neg_ratio
                and all((orig, s) in hprr_outer_pair_hashes for s in ctx.fit_seeds)
            )

            if eff_per_m in seen_signatures:
                equiv_to = seen_signatures[eff_per_m]
                action = f"SKIP_DUPLICATE_IDENTICAL_DATASET_TO_{equiv_to}"
                total_deduplicated_skips += len(ctx.fit_seeds)
            else:
                seen_signatures[eff_per_m] = lbl
                if reusable_primary:
                    action = "REUSE_FROM_PRIMARY_RUN_NO_RETRAINING"
                    total_reused_from_primary += len(ctx.fit_seeds)
                else:
                    action = "TRAIN_FRESH_IF_AUTHORIZED"
                    total_fresh_fits_needed += len(ctx.fit_seeds)

            cap_details.append(
                {
                    "cap_label": lbl,
                    "max_positive_pairs": cap,
                    "per_mature_origin_cap": per_orig_cap,
                    "effective_positives_per_mature_origin": {str(mo): int(v) for mo, v in zip(mature, eff_per_m)},
                    "effective_total_positives": eff_pos,
                    "estimated_supervised_rows_4_to_1": est_rows,
                    "estimated_feature_frame_ram_mib": est_ram_mib,
                    "execution_action": action,
                }
            )

        per_origin_report[str(orig)] = {
            "mature_training_origins": mature,
            "n_mature_origins": n_m,
            "available_positives_per_mature_origin": {str(mo): int(v) for mo, v in avail_per_mature.items()},
            "total_available_positives": total_avail,
            "cap_conditions": cap_details,
        }

    res_snap = collect_resource_snapshot(ctx.primary_run_dir)
    eff_ram_mib = res_snap.get("memory_limits", {}).get("effective_ram_limit_mib")
    feasible_ram = True if eff_ram_mib is None else (peak_est_ram_mib * 4.0 < float(eff_ram_mib))
    feasible_disk = float(res_snap.get("disk_free_gib", 0.0)) >= 10.0

    report = json_safe(
        {
            "status": "PASS",
            "task": "B02_POSITIVE_SAMPLE_SIZE_FEASIBILITY",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "caps_evaluated": [_cap_label(c) for c in caps],
            "negatives_per_positive": int(negatives_per_positive),
            "replace": False,
            "fit_seeds": list(ctx.fit_seeds),
            "total_conditions_raw": len(caps) * len(ctx.outer_origins) * len(ctx.fit_seeds),
            "reused_from_primary_runs": total_reused_from_primary,
            "deduplicated_identical_dataset_skips": total_deduplicated_skips,
            "minimal_fresh_fits_needed": total_fresh_fits_needed,
            "peak_estimated_feature_frame_ram_mib": peak_est_ram_mib,
            "memory_feasible_on_current_host": feasible_ram,
            "disk_feasible_on_current_host": feasible_disk,
            "host_resource_snapshot": res_snap,
            "per_origin": per_origin_report,
        }
    )

    if output_path is not None:
        atomic_write_json(Path(output_path), report)
    return report


def run_b02_positive_sample_size_sensitivity(
    ctx: PrimaryRunContext,
    output_dir: Path,
    isolated_cache_dir: Path,
    *,
    caps: tuple[int | None, ...] = DEFAULT_B02_POSITIVE_CAPS,
    protected_paths: list[Path | None] | None = None,
    interrupt_after_steps: int | None = None,
    emit_terminal_progress: bool = False,
) -> dict[str, Any]:
    """Execute locked B02 positive sample size sensitivity reusing 50k and skipping identical-dataset duplicates."""
    if ctx.panel_df is None or ctx.products_df is None:
        raise RuntimeError("B02 requires panel_df and products_df.")

    feas = estimate_b02_positive_sample_feasibility(ctx, caps=caps)
    checkpoints = ctx.load_all_checkpoints()
    hprr_sel = next(
        r["result"]
        for r in checkpoints.values()
        if r.get("step") == "validation_select_winner" and str(r["hierarchy"].get("family")) == "hprr"
    )
    w_hprr = dict(hprr_sel["winner"]["config"])
    w_cid = str(w_hprr["configuration_id"])

    # Primary outer_eval lookup for strict 50k reuse
    primary_hprr_outer: dict[tuple[int, int], dict[str, Any]] = {}
    for _, rec in checkpoints.items():
        if rec.get("step") == "outer_eval" and str(rec["hierarchy"].get("family")) == "hprr":
            primary_hprr_outer[(int(rec["hierarchy"]["origin"]), int(rec["hierarchy"]["seed"]))] = rec["result"]

    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    category_codes = pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())

    # Isolated write cache for B02 (NEVER mutates primary_cache_dir!)
    iso_pcache = PersistentScientificCache(
        isolated_cache_dir,
        max_disk_gib=20.0,
        enabled=True,
        code_signature=ctx.pipeline_code_sha256,
    )
    aux_cache = AuxiliaryModelCache(max_entries=8, persistent_cache=iso_pcache)

    rows: list[dict[str, Any]] = []
    with Mission07CStageManager(
        output_dir,
        stage_name="lot_b_b02_positive_sample_size",
        protected_paths=protected_paths or [ctx.primary_run_dir, ctx.cache_reader.cache_dir],
        run_fingerprint={"caps": [_cap_label(c) for c in caps], "winner_hprr": w_hprr},
        interrupt_after_steps=interrupt_after_steps,
        emit_terminal_progress=emit_terminal_progress,
    ) as mgr:
        for orig in ctx.outer_origins:
            orig_feas = feas["per_origin"][str(orig)]
            mature = list(orig_feas["mature_training_origins"])
            origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
            sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature)}
            eval_bundle = ctx.get_bundle(orig)
            eval_outcomes = ctx.get_outcomes(orig)
            coh = ctx.get_cohort(orig)
            c_idx = coh.selected_user_indices
            elig = eval_bundle.eligible_candidates[c_idx]
            truth = eval_outcomes.corrected_targets[c_idx]
            uncensored = eval_outcomes.uncensored_mask[c_idx]

            # Cache computed (cap_label, seed) results for deduplication aliasing
            computed_by_cap_seed: dict[tuple[str, int], dict[str, Any]] = {}

            for cond in orig_feas["cap_conditions"]:
                lbl = str(cond["cap_label"])
                cap_val = cond["max_positive_pairs"]
                action = str(cond["execution_action"])

                for seed in ctx.fit_seeds:
                    if action.startswith("SKIP_DUPLICATE_IDENTICAL_DATASET_TO_"):
                        src_lbl = action.replace("SKIP_DUPLICATE_IDENTICAL_DATASET_TO_", "")
                        src_res = computed_by_cap_seed[(src_lbl, seed)]
                        row = {
                            **src_res,
                            "cap_label": lbl,
                            "max_positive_pairs": cap_val,
                            "execution_mode": action,
                            "retrained": False,
                        }
                        rows.append(row)
                        computed_by_cap_seed[(lbl, seed)] = row
                        continue

                    if action == "REUSE_FROM_PRIMARY_RUN_NO_RETRAINING":
                        prim = primary_hprr_outer[(orig, seed)]
                        # Strictly verify pair_sha256 compatibility before reusing!
                        ns_check = NegativeSamplingConfig(
                            mode="corrected_temporal",
                            negatives_per_positive=int(rt_hw.get("negatives_per_positive", 4)),
                            replace=False,
                            distribution="uniform",
                            max_positive_pairs=int(cap_val),
                            exclude_censored_horizons=True,
                            require_exact_origin_snapshot=True,
                            weighting="unit",
                            random_state=int(seed),
                        )
                        _, diag_check = sample_multi_origin_corrected_temporal(
                            origin_pairs, ns_check, fit_cutoff_date=orig
                        )
                        if diag_check["pair_sha256"] == prim.get("supervised_pair_sha256"):
                            row = {
                                "origin_date": int(orig),
                                "seed": int(seed),
                                "configuration_id": w_cid,
                                "cap_label": lbl,
                                "max_positive_pairs": cap_val,
                                "total_available_positives": int(orig_feas["total_available_positives"]),
                                "sampled_positives": int(diag_check["total_positives"]),
                                "sampled_negatives": int(diag_check["total_negatives"]),
                                "total_supervised_rows": int(diag_check["total_rows"]),
                                "supervised_pair_sha256": diag_check["pair_sha256"],
                                "execution_mode": "REUSED_FROM_PRIMARY_RUN_EXACT_PAIR_HASH_MATCH",
                                "retrained": False,
                                "fit_seconds": float(prim["fit_seconds"]),
                                **{
                                    m: float(prim["metrics"][m])
                                    for m in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length")
                                },
                            }
                            rows.append(row)
                            computed_by_cap_seed[(lbl, seed)] = row
                            continue

                    # Fresh targeted fit
                    step_id = f"b02_orig_{orig}_cap_{lbl}_seed_{seed}"

                    def _do_b02(_c=cap_val, _s=seed):
                        t0 = time.perf_counter()
                        ns_cfg = NegativeSamplingConfig(
                            mode="corrected_temporal",
                            negatives_per_positive=int(rt_hw.get("negatives_per_positive", 4)),
                            replace=False,
                            distribution="uniform",
                            max_positive_pairs=_c,
                            exclude_censored_horizons=True,
                            require_exact_origin_snapshot=True,
                            weighting="unit",
                            random_state=int(_s),
                        )
                        sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(
                            origin_pairs, ns_cfg, fit_cutoff_date=orig
                        )
                        hcfg = HPRRConfig(
                            mode="full",
                            logistic_C=float(w_hprr["logistic_C"]),
                            class_weight=w_hprr["class_weight"],
                            neighbors=int(w_hprr["neighbors"]),
                            auxiliary_weight=float(w_hprr["auxiliary_weight"]),
                            neighbor_backend=str(rt_hw.get("neighbor_backend", "blocked_revised_cpu")),  # type: ignore[arg-type]
                            neighbor_dtype=str(rt_hw.get("neighbor_dtype", "float64")),  # type: ignore[arg-type]
                            als_solver_mode=str(rt_hw.get("als_solver_mode", "batched_cpu")),  # type: ignore[arg-type]
                            random_state=int(_s),
                        )
                        m = RevisedHPRRModel(hcfg).fit(
                            eval_bundle,
                            supervised_pairs=sup_pairs,
                            supervised_bundles=sup_bundles,
                            strict_corrected_mode=True,
                            aux_cache=aux_cache,
                        )
                        sc = m.score_batch(c_idx)
                        fit_sec = round(time.perf_counter() - t0, 4)
                        recs = scores_to_top5(sc, elig, top_n=5)
                        pu = evaluate_vectorized(recs, truth, category_codes, eligible_candidates=elig)
                        oracle = evaluate_independent_scalar(recs, truth, category_codes, eligible_candidates=elig)
                        if float(np.max(np.abs(pu - oracle))) > 1e-12:
                            raise AssertionError("B02 scalar oracle mismatch.")
                        agg = aggregate_metrics(
                            pu, recs, len(ctx.product_ids), eligible_candidates=elig, uncensored_mask=uncensored
                        )
                        return {
                            "origin_date": int(orig),
                            "seed": int(_s),
                            "configuration_id": w_cid,
                            "cap_label": lbl,
                            "max_positive_pairs": _c,
                            "total_available_positives": int(orig_feas["total_available_positives"]),
                            "sampled_positives": int(sup_diag["total_positives"]),
                            "sampled_negatives": int(sup_diag["total_negatives"]),
                            "total_supervised_rows": int(sup_diag["total_rows"]),
                            "supervised_pair_sha256": sup_diag["pair_sha256"],
                            "execution_mode": "TRAINED_TARGETED_B02",
                            "retrained": True,
                            "fit_seconds": fit_sec,
                            **{
                                mn: float(agg[mn])
                                for mn in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length")
                            },
                        }

                    row = mgr.run_step(step_id, _do_b02)
                    rows.append(row)
                    computed_by_cap_seed[(lbl, seed)] = row

    res_df = pd.DataFrame(rows)
    out_p = Path(output_dir)
    atomic_write_csv(out_p / "B02_POSITIVE_SAMPLE_SIZE_RESULTS.csv", res_df)
    atomic_write_json(out_p / "POSITIVE_SAMPLE_SIZE_FEASIBILITY.json", feas)
    return {"feasibility": feas, "results_df": res_df}
