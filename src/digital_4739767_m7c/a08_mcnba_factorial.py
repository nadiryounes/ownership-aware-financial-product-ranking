"""LOT A — A08: MC-NBA 5x4x2 factorial extension reusing saved HPRR scores, 2D/3D Pareto, and prespecified paired comparisons (Section 12)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import (
    RELEVANCE_AND_VARIETY_METRICS,
    aggregate_metrics,
    evaluate_vectorized,
)
from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.policies import (
    align_products_to_catalog,
    apply_mc_nba_policy,
    apply_mmr_policy,
    build_age_eligibility_mask,
    extract_pareto_frontier,
)

from .a03_statistical_repro import (
    independent_customer_clustered_inference,
    independent_holm_adjust,
    independent_paired_inference,
)
from .common import AlignmentVerificationError, PrimaryRunContext, atomic_write_csv, json_safe

FACTORIAL_VALUE_WEIGHTS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)
FACTORIAL_CATEGORY_CAPS: tuple[int | None, ...] = (1, 2, 3, None)
FACTORIAL_REGIMES: tuple[tuple[str, bool], ...] = (
    ("ownership_only", False),
    ("ownership_plus_age", True),
)
MMR_LAMBDAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

# Prespecified paired policy comparison family (defined BEFORE executing new evaluations)
PRESPECIFIED_POLICY_COMPARISONS: tuple[dict[str, Any], ...] = (
    {
        "comparison_id": "P01_primary_mcnba_vs_pure_hprr",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mc_nba", "ownership_only", 0.2, 2),
        "policy_b": ("mc_nba", "ownership_only", 0.0, None),
        "description": "Primary MC-NBA (vw=0.20, cap=2) minus pure HPRR ranking (vw=0.00, no cap) under ownership-only.",
    },
    {
        "comparison_id": "P02_value_only_vs_pure_hprr",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mc_nba", "ownership_only", 0.2, None),
        "policy_b": ("mc_nba", "ownership_only", 0.0, None),
        "description": "Value blend only (vw=0.20, no cap) minus pure HPRR ranking.",
    },
    {
        "comparison_id": "P03_cap2_only_vs_pure_hprr",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mc_nba", "ownership_only", 0.0, 2),
        "policy_b": ("mc_nba", "ownership_only", 0.0, None),
        "description": "Soft category cap=2 only (vw=0.00) minus pure HPRR ranking.",
    },
    {
        "comparison_id": "P04_cap1_vs_cap2_at_vw020",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mc_nba", "ownership_only", 0.2, 1),
        "policy_b": ("mc_nba", "ownership_only", 0.2, 2),
        "description": "Stricter soft cap=1 minus primary cap=2 at vw=0.20.",
    },
    {
        "comparison_id": "P05_cap3_vs_cap2_at_vw020",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mc_nba", "ownership_only", 0.2, 3),
        "policy_b": ("mc_nba", "ownership_only", 0.2, 2),
        "description": "Relaxed soft cap=3 minus primary cap=2 at vw=0.20.",
    },
    {
        "comparison_id": "P06_vw040_vs_vw020_at_cap2",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mc_nba", "ownership_only", 0.4, 2),
        "policy_b": ("mc_nba", "ownership_only", 0.2, 2),
        "description": "Higher value weight (0.40) minus primary (0.20) at soft cap=2.",
    },
    {
        "comparison_id": "P07_mmr050_vs_primary_mcnba",
        "family": "ownership_only_policy_tradeoffs",
        "policy_a": ("mmr", "ownership_only", 0.5, None),
        "policy_b": ("mc_nba", "ownership_only", 0.2, 2),
        "description": "Balanced MMR (lambda=0.50) minus primary MC-NBA (vw=0.20, cap=2) under ownership-only.",
    },
    {
        "comparison_id": "P08_age_regime_effect_on_primary_mcnba",
        "family": "eligibility_regime_age_effect",
        "policy_a": ("mc_nba", "ownership_plus_age", 0.2, 2),
        "policy_b": ("mc_nba", "ownership_only", 0.2, 2),
        "description": "Illustrative ownership+age minus ownership-only on primary MC-NBA (vw=0.20, cap=2).",
    },
    {
        "comparison_id": "P09_age_regime_effect_on_pure_hprr",
        "family": "eligibility_regime_age_effect",
        "policy_a": ("mc_nba", "ownership_plus_age", 0.0, None),
        "policy_b": ("mc_nba", "ownership_only", 0.0, None),
        "description": "Illustrative ownership+age minus ownership-only on pure HPRR ranking (vw=0.00, no cap).",
    },
)


def _compute_category_and_violation_diagnostics(
    recs: np.ndarray,
    regime_eligible_mask: np.ndarray,
    category_names: np.ndarray,
) -> dict[str, Any]:
    n_users = recs.shape[0]
    violations = 0
    distinct_cats = np.zeros(n_users, dtype=np.float64)
    cat_counts: dict[str, int] = {}
    total_slots = 0

    for u in range(n_users):
        row_cats: set[str] = set()
        for item in recs[u]:
            iv = int(item)
            if iv < 0:
                continue
            if not bool(regime_eligible_mask[u, iv]):
                violations += 1
            cname = str(category_names[iv])
            row_cats.add(cname)
            cat_counts[cname] = cat_counts.get(cname, 0) + 1
            total_slots += 1
        distinct_cats[u] = float(len(row_cats))

    cat_shares = {k: round(float(v / total_slots), 6) for k, v in sorted(cat_counts.items())} if total_slots > 0 else {}
    return {
        "eligibility_violations": int(violations),
        "mean_distinct_categories": float(distinct_cats.mean()) if n_users else 0.0,
        "variety_normalized_by_5": float((distinct_cats / 5.0).mean()) if n_users else 0.0,
        "total_recommended_slots": int(total_slots),
        "category_slot_counts_json": json.dumps(dict(sorted(cat_counts.items())), sort_keys=True),
        "category_slot_shares_json": json.dumps(cat_shares, sort_keys=True),
    }


def run_a08_mcnba_factorial(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    historical_repro_tol: float = 1e-12,
) -> dict[str, Any]:
    """Run 5x4x2 MC-NBA factorial + MMR comparator directly on saved HPRR score matrices (zero retraining)."""
    if ctx.products_df is None:
        raise RuntimeError("A08 requires products_df for margins, costs, categories, and illustrative age rules.")

    products_aligned = align_products_to_catalog(ctx.products_df, ctx.product_ids)
    category_names = products_aligned["category"].astype(str).to_numpy()
    category_codes = pd.Categorical(products_aligned["category"].astype(str)).codes.astype(np.int32)
    checkpoints = ctx.load_all_checkpoints()
    n_items = len(ctx.product_ids)

    # Locate the 9 HPRR score matrices & historical policies_and_pareto checkpoints
    hprr_score_refs: dict[tuple[int, int], tuple[str, str]] = {}
    hist_policy_rows: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for key, rec in sorted(checkpoints.items()):
        st = rec.get("step")
        hier = rec.get("hierarchy", {})
        if st == "outer_eval" and str(hier.get("family")) == "hprr":
            res = rec.get("result", {})
            if res.get("status") == "TRAINED" and "hprr_scores_sha256" in res:
                hprr_score_refs[(int(hier["origin"]), int(hier["seed"]))] = (
                    f"{key}__scores",
                    str(res["hprr_scores_sha256"]),
                )
        elif st == "policies_and_pareto":
            res = rec.get("result", {})
            hist_policy_rows[(int(hier["origin"]), int(hier["seed"]))] = list(res.get("policy_rows", []))

    needed_pol_keys = {
        p_key
        for comp in PRESPECIFIED_POLICY_COMPARISONS
        for p_key in (comp["policy_a"], comp["policy_b"])
    }

    # Store per-user ndcg@5 and ncv@5 for prespecified policy comparisons only
    ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")
    ncv_col = RELEVANCE_AND_VARIETY_METRICS.index("ncv@5")
    policy_user_vecs: dict[tuple[str, str, float, int | None], dict[int, dict[int, tuple[np.ndarray, np.ndarray]]]] = {
        pk: {o: {} for o in ctx.outer_origins} for pk in needed_pol_keys
    }

    cohorts_cids: dict[int, tuple[str, ...]] = {}
    per_eval_rows: list[dict[str, Any]] = []
    repro_checks: list[dict[str, Any]] = []
    max_hist_repro_diff = 0.0
    short_list_details: list[dict[str, Any]] = []

    mcnba_eval_count = 0
    mmr_eval_count = 0

    for orig in ctx.outer_origins:
        bundle = ctx.get_bundle(orig)
        outcomes = ctx.get_outcomes(orig)
        coh = ctx.get_cohort(orig)
        exp_sha = ctx.get_expected_cohort_sha256(orig)
        if exp_sha is not None and coh.cohort_sha256 != exp_sha:
            raise AlignmentVerificationError(f"A08 cohort_sha256 mismatch at origin {orig}.")
        cohorts_cids[orig] = coh.selected_customer_ids

        c_idx = coh.selected_user_indices
        elig_own = bundle.eligible_candidates[c_idx]
        truth = outcomes.corrected_targets[c_idx]
        uncensored = outcomes.uncensored_mask[c_idx]
        prof_sub = bundle.profiles.iloc[c_idx].reset_index(drop=True)
        elig_age = elig_own & build_age_eligibility_mask(prof_sub, products_aligned)

        for seed in ctx.fit_seeds:
            if (orig, seed) not in hprr_score_refs:
                raise AlignmentVerificationError(f"Missing saved HPRR score matrix for origin={orig}, seed={seed}.")
            s_key, s_sha = hprr_score_refs[(orig, seed)]
            scores_mat = ctx.load_working_array(s_key, s_sha)
            if scores_mat.shape != (len(c_idx), n_items):
                raise AlignmentVerificationError(
                    f"HPRR score shape mismatch for {orig}/{seed}: got {scores_mat.shape}, expected {(len(c_idx), n_items)}."
                )

            hist_lookup = {
                (str(r["policy"]), str(r["eligibility_regime"]), float(r["parameter"])): r
                for r in hist_policy_rows.get((orig, seed), [])
            }

            for regime_name, age_flag in FACTORIAL_REGIMES:
                regime_elig = elig_age if age_flag else elig_own
                elig_union_items = int(regime_elig.any(axis=0).sum())

                # 1. MC-NBA 5 x 4 factorial
                for vw in FACTORIAL_VALUE_WEIGHTS:
                    for cap in FACTORIAL_CATEGORY_CAPS:
                        pout = apply_mc_nba_policy(
                            scores_mat,
                            elig_own,
                            ctx.products_df,
                            value_weight=vw,
                            apply_age_rules=age_flag,
                            profiles_df=prof_sub if age_flag else None,
                            max_per_category=cap,
                            top_n=5,
                            product_ids=ctx.product_ids,
                        )
                        pu = evaluate_vectorized(
                            pout.recommendations, truth, category_codes, eligible_candidates=elig_own
                        )
                        agg = aggregate_metrics(
                            pu,
                            pout.recommendations,
                            n_items,
                            eligible_candidates=elig_own,
                            uncensored_mask=uncensored,
                        )
                        cat_diag = _compute_category_and_violation_diagnostics(
                            pout.recommendations, regime_elig, category_names
                        )
                        if cat_diag["eligibility_violations"] != 0:
                            raise AssertionError(
                                f"Eligibility violation in MC-NBA ({orig}/{seed}/{regime_name}/vw={vw}/cap={cap})."
                            )

                        valid_recs = pout.recommendations[pout.recommendations >= 0]
                        cov_elig_union = (
                            float(len(np.unique(valid_recs)) / elig_union_items) if (len(valid_recs) and elig_union_items > 0) else 0.0
                        )

                        # Verify exact reproduction of historical cap=2 points
                        repro_diff = None
                        if cap == 2 and ("mc_nba", regime_name, vw) in hist_lookup:
                            hrow = hist_lookup[("mc_nba", regime_name, vw)]
                            diffs = [
                                abs(float(agg[m]) - float(hrow[m]))
                                for m in ("ndcg@5", "ncv@5", "coverage", "mean_list_length")
                                if m in hrow
                            ]
                            repro_diff = float(max(diffs)) if diffs else 0.0
                            max_hist_repro_diff = max(max_hist_repro_diff, repro_diff)
                            repro_checks.append(
                                {
                                    "origin_date": orig,
                                    "seed": seed,
                                    "policy": "mc_nba",
                                    "regime": regime_name,
                                    "parameter": vw,
                                    "cap": cap,
                                    "max_abs_diff": repro_diff,
                                    "within_tol": repro_diff <= historical_repro_tol,
                                }
                            )
                            if repro_diff > historical_repro_tol:
                                raise AssertionError(
                                    f"Historical MC-NBA reproduction failed for {orig}/{seed}/{regime_name}/vw={vw}: diff={repro_diff:.3e}"
                                )

                        pk = ("mc_nba", regime_name, float(vw), cap)
                        if pk in policy_user_vecs:
                            policy_user_vecs[pk][orig][seed] = (pu[:, ndcg_col].copy(), pu[:, ncv_col].copy())

                        len_hist = {str(k): int((pout.list_lengths == k).sum()) for k in range(6)}
                        row = {
                            "policy": "mc_nba",
                            "eligibility_regime": regime_name,
                            "value_weight": float(vw),
                            "soft_category_cap": "none" if cap is None else str(int(cap)),
                            "mmr_lambda": None,
                            "origin_date": int(orig),
                            "seed": int(seed),
                            "aggregation_level": "per_seed",
                            "ndcg@5": float(agg["ndcg@5"]),
                            "map@5": float(agg["map@5"]),
                            "precision@5": float(agg["precision@5"]),
                            "recall@5": float(agg["recall@5"]),
                            "hitrate@5": float(agg["hitrate@5"]),
                            "f1@5": float(agg["f1@5"]),
                            "ncv@5": float(agg["ncv@5"]),
                            "coverage": float(agg["coverage"]),
                            "coverage_over_eligible_union": cov_elig_union,
                            "mean_list_length": float(agg["mean_list_length"]),
                            "short_list_count": int(pout.short_list_count),
                            "empty_list_count": int(pout.empty_list_count),
                            "filled_after_cap_count": int(pout.filled_after_cap_count),
                            "historical_repro_max_abs_diff": repro_diff,
                            "synthetic_policy_params_disclaimer": True,
                            **cat_diag,
                        }
                        per_eval_rows.append(row)
                        mcnba_eval_count += 1
                        if pout.short_list_count > 0 or pout.empty_list_count > 0 or pout.filled_after_cap_count > 0:
                            short_list_details.append(
                                {
                                    "policy": "mc_nba",
                                    "eligibility_regime": regime_name,
                                    "value_weight": float(vw),
                                    "soft_category_cap": "none" if cap is None else int(cap),
                                    "origin_date": int(orig),
                                    "seed": int(seed),
                                    "short_list_count": int(pout.short_list_count),
                                    "empty_list_count": int(pout.empty_list_count),
                                    "filled_after_cap_count": int(pout.filled_after_cap_count),
                                    "length_histogram": len_hist,
                                }
                            )

                # 2. MMR comparator
                for lam in MMR_LAMBDAS:
                    pout = apply_mmr_policy(
                        scores_mat,
                        elig_own,
                        ctx.products_df,
                        mmr_lambda=lam,
                        apply_age_rules=age_flag,
                        profiles_df=prof_sub if age_flag else None,
                        top_n=5,
                        product_ids=ctx.product_ids,
                    )
                    pu = evaluate_vectorized(
                        pout.recommendations, truth, category_codes, eligible_candidates=elig_own
                    )
                    agg = aggregate_metrics(
                        pu,
                        pout.recommendations,
                        n_items,
                        eligible_candidates=elig_own,
                        uncensored_mask=uncensored,
                    )
                    cat_diag = _compute_category_and_violation_diagnostics(
                        pout.recommendations, regime_elig, category_names
                    )
                    if cat_diag["eligibility_violations"] != 0:
                        raise AssertionError(f"Eligibility violation in MMR ({orig}/{seed}/{regime_name}/lam={lam}).")
                    valid_recs = pout.recommendations[pout.recommendations >= 0]
                    cov_elig_union = (
                        float(len(np.unique(valid_recs)) / elig_union_items) if (len(valid_recs) and elig_union_items > 0) else 0.0
                    )

                    repro_diff = None
                    if ("mmr", regime_name, lam) in hist_lookup:
                        hrow = hist_lookup[("mmr", regime_name, lam)]
                        diffs = [
                            abs(float(agg[m]) - float(hrow[m]))
                            for m in ("ndcg@5", "ncv@5", "coverage", "mean_list_length")
                            if m in hrow
                        ]
                        repro_diff = float(max(diffs)) if diffs else 0.0
                        max_hist_repro_diff = max(max_hist_repro_diff, repro_diff)
                        repro_checks.append(
                            {
                                "origin_date": orig,
                                "seed": seed,
                                "policy": "mmr",
                                "regime": regime_name,
                                "parameter": lam,
                                "cap": None,
                                "max_abs_diff": repro_diff,
                                "within_tol": repro_diff <= historical_repro_tol,
                            }
                        )
                        if repro_diff > historical_repro_tol:
                            raise AssertionError(
                                f"Historical MMR reproduction failed for {orig}/{seed}/{regime_name}/lam={lam}: diff={repro_diff:.3e}"
                            )

                    pk = ("mmr", regime_name, float(lam), None)
                    if pk in policy_user_vecs:
                        policy_user_vecs[pk][orig][seed] = (pu[:, ndcg_col].copy(), pu[:, ncv_col].copy())

                    per_eval_rows.append(
                        {
                            "policy": "mmr",
                            "eligibility_regime": regime_name,
                            "value_weight": None,
                            "soft_category_cap": "none",
                            "mmr_lambda": float(lam),
                            "origin_date": int(orig),
                            "seed": int(seed),
                            "aggregation_level": "per_seed",
                            "ndcg@5": float(agg["ndcg@5"]),
                            "map@5": float(agg["map@5"]),
                            "precision@5": float(agg["precision@5"]),
                            "recall@5": float(agg["recall@5"]),
                            "hitrate@5": float(agg["hitrate@5"]),
                            "f1@5": float(agg["f1@5"]),
                            "ncv@5": float(agg["ncv@5"]),
                            "coverage": float(agg["coverage"]),
                            "coverage_over_eligible_union": cov_elig_union,
                            "mean_list_length": float(agg["mean_list_length"]),
                            "short_list_count": int(pout.short_list_count),
                            "empty_list_count": int(pout.empty_list_count),
                            "filled_after_cap_count": int(pout.filled_after_cap_count),
                            "historical_repro_max_abs_diff": repro_diff,
                            "synthetic_policy_params_disclaimer": True,
                            **cat_diag,
                        }
                    )
                    mmr_eval_count += 1

    factorial_df = pd.DataFrame(per_eval_rows)

    # Seed-averaged tables per origin AND pooled across origins for Pareto 2D & 3D
    metric_cols = [
        "ndcg@5",
        "map@5",
        "precision@5",
        "recall@5",
        "hitrate@5",
        "f1@5",
        "ncv@5",
        "coverage",
        "coverage_over_eligible_union",
        "mean_list_length",
        "short_list_count",
        "empty_list_count",
        "filled_after_cap_count",
        "mean_distinct_categories",
        "variety_normalized_by_5",
    ]
    key_cols = ["policy", "eligibility_regime", "value_weight", "soft_category_cap", "mmr_lambda"]

    per_origin_avg = (
        factorial_df.groupby(["origin_date", *key_cols], dropna=False, as_index=False)[metric_cols].mean()
    )
    pooled_avg = (
        per_origin_avg.groupby(key_cols, dropna=False, as_index=False)[metric_cols].mean()
    )
    pooled_avg.insert(0, "origin_date", "pooled_3_origins")
    per_origin_avg["origin_date"] = per_origin_avg["origin_date"].astype(str)
    combined_for_pareto = pd.concat([per_origin_avg, pooled_avg], ignore_index=True)

    pareto_2d_frames: list[pd.DataFrame] = []
    pareto_3d_frames: list[pd.DataFrame] = []
    for (orig_label, regime_name), grp in combined_for_pareto.groupby(["origin_date", "eligibility_regime"], sort=True):
        p2 = extract_pareto_frontier(grp, maximize_cols=("ndcg@5", "ncv@5"))
        p2["pareto_objectives"] = "ndcg@5;ncv@5"
        p2["outer_selection_prohibited_note"] = "Pareto front is descriptive; no single policy is selected a posteriori on outer cutoffs."
        pareto_2d_frames.append(p2)

        p3 = extract_pareto_frontier(grp, maximize_cols=("ndcg@5", "ncv@5", "coverage"))
        p3["pareto_objectives"] = "ndcg@5;ncv@5;coverage"
        p3["outer_selection_prohibited_note"] = "Pareto front is descriptive; no single policy is selected a posteriori on outer cutoffs."
        pareto_3d_frames.append(p3)

    pareto_2d_df = pd.concat(pareto_2d_frames, ignore_index=True) if pareto_2d_frames else pd.DataFrame()
    pareto_3d_df = pd.concat(pareto_3d_frames, ignore_index=True) if pareto_3d_frames else pd.DataFrame()

    # Prespecified paired policy comparisons (averaged across seeds per customer -> customer-clustered multi-origin + per-origin + Holm)
    paired_policy_rows: list[dict[str, Any]] = []
    for metric_idx, metric_name in ((0, "ndcg@5"), (1, "ncv@5")):
        # Multi-origin customer-clustered grouped by prespecified comparison family
        by_family_pooled: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for comp in PRESPECIFIED_POLICY_COMPARISONS:
            pa, pb = comp["policy_a"], comp["policy_b"]
            orig_deltas: dict[int, dict[str, float]] = {}
            for orig in ctx.outer_origins:
                cids = cohorts_cids[orig]
                seeds_a = sorted(policy_user_vecs[pa][orig].keys())
                seeds_b = sorted(policy_user_vecs[pb][orig].keys())
                if seeds_a != seeds_b or not seeds_a:
                    raise AlignmentVerificationError(f"Seed alignment missing for policy comparison {comp['comparison_id']} at {orig}.")
                va = np.mean(np.vstack([policy_user_vecs[pa][orig][s][metric_idx] for s in seeds_a]), axis=0)
                vb = np.mean(np.vstack([policy_user_vecs[pb][orig][s][metric_idx] for s in seeds_b]), axis=0)
                diff = va - vb
                orig_deltas[orig] = {cid: float(dv) for cid, dv in zip(cids, diff)}

                inf_o = independent_paired_inference(
                    diff,
                    seed=ctx.statistics_seed,
                    bootstrap=ctx.bootstrap_replications,
                    permutations=ctx.permutation_replications,
                )
                paired_policy_rows.append(
                    {
                        "scope": "per_origin",
                        "origin_date": str(orig),
                        "comparison_id": comp["comparison_id"],
                        "comparison_family": comp["family"],
                        "metric": metric_name,
                        "policy_a": str(pa),
                        "policy_b": str(pb),
                        "description": comp["description"],
                        "n_units": inf_o["n_units"],
                        "n_multi_origin_customers": 0,
                        "mean_diff": inf_o["mean_diff"],
                        "ci_low": inf_o["ci_low"],
                        "ci_high": inf_o["ci_high"],
                        "extreme_count": inf_o["extreme_count"],
                        "p_numerator": inf_o["p_numerator"],
                        "p_denominator": inf_o["p_denominator"],
                        "raw_p": inf_o["raw_p"],
                        "p_min_resolution": inf_o["p_min_resolution"],
                        "holm_adjusted_p": None,  # Filled per (metric, family, origin) below
                        "holm_family_size": None,
                    }
                )

            inf_p = independent_customer_clustered_inference(
                orig_deltas,
                seed=ctx.statistics_seed,
                bootstrap=ctx.bootstrap_replications,
                permutations=ctx.permutation_replications,
            )
            by_family_pooled.setdefault(comp["family"], []).append((comp, inf_p))

        # Apply Holm per (metric_name, comparison_family) on pooled clustered results
        for fam_name, items in by_family_pooled.items():
            adj_p = independent_holm_adjust([inf["raw_p"] for _, inf in items])
            for (comp, inf), hp in zip(items, adj_p):
                paired_policy_rows.append(
                    {
                        "scope": "multi_origin_customer_clustered",
                        "origin_date": ";".join(str(o) for o in ctx.outer_origins),
                        "comparison_id": comp["comparison_id"],
                        "comparison_family": fam_name,
                        "metric": metric_name,
                        "policy_a": str(comp["policy_a"]),
                        "policy_b": str(comp["policy_b"]),
                        "description": comp["description"],
                        "n_units": inf["n_unique_customers"],
                        "n_multi_origin_customers": inf["n_multi_origin_customers"],
                        "mean_diff": inf["mean_diff"],
                        "ci_low": inf["ci_low"],
                        "ci_high": inf["ci_high"],
                        "extreme_count": inf["extreme_count"],
                        "p_numerator": inf["p_numerator"],
                        "p_denominator": inf["p_denominator"],
                        "raw_p": inf["raw_p"],
                        "p_min_resolution": inf["p_min_resolution"],
                        "holm_adjusted_p": float(hp),
                        "holm_family_size": len(items),
                    }
                )

    policy_paired_df = pd.DataFrame(paired_policy_rows)
    # Apply Holm per (origin, comparison_family, metric) for per_origin rows
    if not policy_paired_df.empty:
        per_orig_mask = policy_paired_df["scope"] == "per_origin"
        for (orig_s, fam_s, m_s), grp_idx in policy_paired_df.loc[per_orig_mask].groupby(
            ["origin_date", "comparison_family", "metric"]
        ).groups.items():
            idxs = list(grp_idx)
            raws = [float(policy_paired_df.loc[i, "raw_p"]) for i in idxs]
            adjs = independent_holm_adjust(raws)
            for i, hp in zip(idxs, adjs):
                policy_paired_df.loc[i, "holm_adjusted_p"] = float(hp)
                policy_paired_df.loc[i, "holm_family_size"] = int(len(idxs))

    short_diag = json_safe(
        {
            "status": "PASS",
            "task": "A08_MCNBA_FACTORIAL_AND_SHORT_LIST_DIAGNOSTICS",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hprr_retraining_performed": False,
            "mcnba_evaluations_completed": mcnba_eval_count,
            "mmr_evaluations_completed": mmr_eval_count,
            "expected_mcnba_factorial_count": len(FACTORIAL_VALUE_WEIGHTS) * len(FACTORIAL_CATEGORY_CAPS) * len(FACTORIAL_REGIMES) * len(ctx.outer_origins) * len(ctx.fit_seeds),
            "historical_reproduction": {
                "checked_points": len(repro_checks),
                "max_abs_diff": max_hist_repro_diff,
                "tolerance": historical_repro_tol,
                "all_within_tolerance": all(c["within_tol"] for c in repro_checks),
            },
            "synthetic_parameters_disclaimer": (
                "Expected margins, contact costs, and min/max age rules used in MC-NBA and ownership_plus_age "
                "are synthetic illustrative experimental parameters from products.csv; they do NOT represent "
                "operational Santander banking policies or regulatory eligibility rules."
            ),
            "no_outer_winner_selected_disclaimer": (
                "All factorial points and 2D/3D Pareto frontiers are reported descriptively; no single universal "
                "optimal policy is selected a posteriori on the outer evaluation cutoffs."
            ),
            "total_eligibility_violations": int(factorial_df["eligibility_violations"].sum()),
            "max_short_list_count_observed": int(factorial_df["short_list_count"].max()),
            "max_empty_list_count_observed": int(factorial_df["empty_list_count"].max()),
            "max_filled_after_cap_count_observed": int(factorial_df["filled_after_cap_count"].max()),
            "entries_with_short_empty_or_backfill": short_list_details[:200],
        }
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_csv(out_dir / "MCNBA_FACTORIAL_RESULTS.csv", factorial_df)
        atomic_write_csv(out_dir / "PARETO_FRONT_2D.csv", pareto_2d_df)
        atomic_write_csv(out_dir / "PARETO_FRONT_3D.csv", pareto_3d_df)
        atomic_write_csv(out_dir / "POLICY_PAIRED_COMPARISONS.csv", policy_paired_df)
        atomic_write_json(out_dir / "SHORT_LIST_DIAGNOSTICS.json", short_diag)

    return {
        "factorial_df": factorial_df,
        "pareto_2d_df": pareto_2d_df,
        "pareto_3d_df": pareto_3d_df,
        "policy_paired_df": policy_paired_df,
        "short_list_diagnostics": short_diag,
    }
