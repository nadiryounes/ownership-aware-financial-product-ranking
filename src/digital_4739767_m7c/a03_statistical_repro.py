"""LOT A — A03: Independent statistical recalculation from 72 outer + 144 ablation NPY matrices (Section 7)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS
from digital_4739767_m4.orchestrator import atomic_write_json

from .common import AlignmentVerificationError, PrimaryRunContext, atomic_write_csv, json_safe

# Original 12 non-full ablations from Mission 03 EXPERIMENTAL_PROTOCOL.md (retained for transparency alongside the 15-ablation family)
ORIGINAL_12_PRESPECIFIED_ABLATIONS: tuple[str, ...] = (
    "logistic_only",
    "auxiliary_only",
    "drop_customer_training_product_count",
    "drop_age",
    "drop_seniority_months",
    "drop_all_three_user_constant_features",
    "drop_cluster_item_cf",
    "drop_als",
    "drop_segment_popularity",
    "drop_demographic_propensity",
    "drop_product_popularity",
    "demographic_profile_only",
)


def independent_holm_adjust(p_values: list[float]) -> list[float]:
    """Independent step-down Holm-Bonferroni correction matching exact mathematical definition."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    out = [0.0] * m
    running = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        adj = min(1.0, (m - rank) * pval)
        running = max(running, adj)
        out[orig_idx] = running
    return out


def independent_paired_inference(
    diffs: np.ndarray,
    *,
    seed: int = 42,
    bootstrap: int = 1000,
    permutations: int = 10000,
    batch_size: int = 100,
) -> dict[str, Any]:
    """Independent paired bootstrap (95% percentile CI) and two-sided sign-flip permutation test (+1 correction)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = int(len(d))
    if n == 0:
        raise ValueError("Paired difference vector cannot be empty.")
    obs = float(d.mean())
    rng = np.random.default_rng(int(seed))

    boot_means = np.empty(int(bootstrap), dtype=np.float64)
    for b in range(int(bootstrap)):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(d[idx].mean())
    ci_low, ci_high = [float(x) for x in np.quantile(boot_means, [0.025, 0.975], method="linear")]

    extreme = 0
    done = 0
    abs_obs = abs(obs)
    choices = np.asarray([-1, 1], dtype=np.int8)
    while done < int(permutations):
        cur = min(int(batch_size), int(permutations) - done)
        signs = rng.choice(choices, size=(cur, n))
        perm_means = (signs * d).mean(axis=1)
        extreme += int(np.sum(np.abs(perm_means) >= abs_obs))
        done += cur

    denom = int(permutations) + 1
    raw_p = float((extreme + 1) / denom)
    return {
        "n_units": n,
        "mean_diff": obs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "extreme_count": int(extreme),
        "p_numerator": int(extreme + 1),
        "p_denominator": int(denom),
        "raw_p": raw_p,
        "p_min_resolution": float(1.0 / denom),
        "bootstrap_replications": int(bootstrap),
        "permutation_replications": int(permutations),
    }


def independent_customer_clustered_inference(
    origin_customer_diffs: dict[int, dict[str, float]],
    *,
    seed: int = 42,
    bootstrap: int = 1000,
    permutations: int = 10000,
) -> dict[str, Any]:
    """Independent customer-clustered multi-origin paired inference (equal origin weight, zero pseudoreplication)."""
    origins = sorted(int(o) for o in origin_customer_diffs.keys())
    if not origins:
        raise ValueError("origin_customer_diffs cannot be empty.")
    all_cids = sorted({cid for mp in origin_customer_diffs.values() for cid in mp.keys()})
    cid_to_idx = {cid: i for i, cid in enumerate(all_cids)}
    n_clust = len(all_cids)
    n_orig = len(origins)

    mat = np.zeros((n_clust, n_orig), dtype=np.float64)
    present = np.zeros((n_clust, n_orig), dtype=bool)
    for col, orig in enumerate(origins):
        for cid, val in origin_customer_diffs[orig].items():
            c = cid_to_idx[cid]
            mat[c, col] = float(val)
            present[c, col] = True

    orig_counts = present.sum(axis=0).astype(np.float64)
    if np.any(orig_counts <= 0):
        raise ValueError("Origin with zero observations encountered.")
    multi_origin_customers = int((present.sum(axis=1) > 1).sum())

    # Exact linear cluster influence score under equal_origin_weight:
    # mean(cluster_scores) == (1 / n_orig) * sum_o mean(delta_o) identically.
    cluster_scores = (mat / (float(n_orig) * orig_counts[None, :])).sum(axis=1) * float(n_clust)
    inf = independent_paired_inference(
        cluster_scores,
        seed=seed,
        bootstrap=bootstrap,
        permutations=permutations,
    )
    return {
        "unit": "customer_cluster",
        "origin_weighting": "equal_origin_weight",
        "origins": origins,
        "n_unique_customers": int(n_clust),
        "n_multi_origin_customers": multi_origin_customers,
        "n_origin_customer_rows": int(present.sum()),
        "mean_diff": inf["mean_diff"],
        "ci_low": inf["ci_low"],
        "ci_high": inf["ci_high"],
        "extreme_count": inf["extreme_count"],
        "p_numerator": inf["p_numerator"],
        "p_denominator": inf["p_denominator"],
        "raw_p": inf["raw_p"],
        "p_min_resolution": inf["p_min_resolution"],
        "bootstrap_replications": int(bootstrap),
        "permutation_replications": int(permutations),
    }


def _aggregate_customer_seeds(
    seed_vecs: list[np.ndarray],
    seed_customer_ids: list[tuple[str, ...]],
) -> tuple[np.ndarray, dict[str, Any]]:
    ref_cids = seed_customer_ids[0]
    for s_idx, cids in enumerate(seed_customer_ids[1:], start=1):
        if cids != ref_cids:
            raise AlignmentVerificationError(f"Customer ID alignment mismatch across seeds (seed slot {s_idx}).")
    stacked = np.vstack([np.asarray(v, dtype=np.float64) for v in seed_vecs])
    per_seed_means = stacked.mean(axis=1)
    return stacked.mean(axis=0), {
        "n_seeds": int(len(seed_vecs)),
        "per_seed_means": [float(x) for x in per_seed_means],
        "mean_across_seeds": float(per_seed_means.mean()),
        "std_across_seeds": float(per_seed_means.std(ddof=1)) if len(per_seed_means) > 1 else 0.0,
    }


def run_a03_statistical_reproduction(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    repro_tol: float = 1e-12,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Independently reproduce all outer & ablation statistical inference from verified NPY matrices."""
    ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")
    checkpoints = ctx.load_all_checkpoints()
    agg_summary = ctx.aggregate_export.get("aggregate_summary", {})
    exported_stats = agg_summary.get("statistical_inference", {})
    exported_ab_stats = agg_summary.get("hprr_ablations", {}).get("paired_inference_vs_full_hprr", {})

    # Verify cohort alignment first for every outer origin
    cohorts: dict[int, tuple[str, ...]] = {}
    for orig in ctx.outer_origins:
        coh = ctx.get_cohort(orig)
        exp_sha = ctx.get_expected_cohort_sha256(orig)
        if exp_sha is None or coh.cohort_sha256 != exp_sha:
            raise AlignmentVerificationError(
                f"Cannot execute A03 for origin {orig}: cohort_sha256 mismatch (expected={exp_sha}, actual={coh.cohort_sha256})."
            )
        cohorts[orig] = coh.selected_customer_ids

    # 1. Load outer_eval matrices (72 on ENSET = 8 families x 3 origins x 3 seeds)
    outer_by_orig_fam: dict[int, dict[str, list[tuple[int, np.ndarray]]]] = {o: {} for o in ctx.outer_origins}
    outer_matrix_count = 0
    for key, rec in sorted(checkpoints.items()):
        if rec.get("step") != "outer_eval":
            continue
        res = rec.get("result", {})
        if res.get("status") != "TRAINED" or "per_user_metrics_sha256" not in res:
            continue
        orig = int(rec["hierarchy"]["origin"])
        fam = str(rec["hierarchy"]["family"])
        seed = int(rec["hierarchy"]["seed"])
        if orig not in cohorts:
            continue
        if res.get("cohort_sha256") != ctx.get_expected_cohort_sha256(orig):
            raise AlignmentVerificationError(f"Checkpoint {key} cohort_sha256 mismatch.")
        arr = ctx.load_working_array(key, str(res["per_user_metrics_sha256"]))
        if arr.shape[0] != len(cohorts[orig]):
            raise AlignmentVerificationError(f"Row count mismatch for {key}: {arr.shape[0]} vs {len(cohorts[orig])}.")
        outer_by_orig_fam[orig].setdefault(fam, []).append((seed, arr[:, ndcg_col]))
        outer_matrix_count += 1

    # Seed aggregation (no pseudoreplication!)
    outer_cust_avg: dict[int, dict[str, np.ndarray]] = {o: {} for o in ctx.outer_origins}
    outer_seed_summaries: dict[str, dict[str, Any]] = {}
    for orig in ctx.outer_origins:
        outer_seed_summaries[str(orig)] = {}
        for fam, pairs in sorted(outer_by_orig_fam[orig].items()):
            pairs_sorted = sorted(pairs, key=lambda x: x[0])
            seeds_found = [s for s, _ in pairs_sorted]
            if seeds_found != sorted(ctx.fit_seeds):
                raise AlignmentVerificationError(
                    f"Incomplete seed set for outer_eval {orig}/{fam}: found {seeds_found}, expected {sorted(ctx.fit_seeds)}."
                )
            avg_vec, s_sum = _aggregate_customer_seeds(
                [v for _, v in pairs_sorted],
                [cohorts[orig] for _ in pairs_sorted],
            )
            outer_cust_avg[orig][fam] = avg_vec
            outer_seed_summaries[str(orig)][fam] = s_sum

    # 2. Paired comparisons vs HPRR (per-origin & customer-clustered multi-origin)
    baseline_fams = [f for f in ctx.families if f != "hprr"]
    paired_rows: list[dict[str, Any]] = []
    repro_diffs: list[dict[str, Any]] = []
    max_abs_diff_outer = 0.0

    pooled_deltas: dict[str, dict[int, dict[str, float]]] = {}
    per_origin_raw_entries: list[dict[str, Any]] = []

    for orig in ctx.outer_origins:
        h_vec = outer_cust_avg[orig]["hprr"]
        cids = cohorts[orig]
        orig_infs: list[tuple[str, dict[str, Any]]] = []
        for bf in baseline_fams:
            if bf not in outer_cust_avg[orig]:
                continue
            b_vec = outer_cust_avg[orig][bf]
            diff = h_vec - b_vec
            inf = independent_paired_inference(
                diff,
                seed=ctx.statistics_seed,
                bootstrap=ctx.bootstrap_replications,
                permutations=ctx.permutation_replications,
            )
            orig_infs.append((bf, inf))
            pooled_deltas.setdefault(bf, {})[orig] = {cid: float(dv) for cid, dv in zip(cids, diff)}

        holm_7 = independent_holm_adjust([inf["raw_p"] for _, inf in orig_infs])
        exp_orig_map = exported_stats.get("per_origin_paired_vs_hprr", {}).get(str(orig), {})
        for (bf, inf), hp7 in zip(orig_infs, holm_7):
            inf["holm_adjusted_p_family_7_per_origin"] = float(hp7)
            exp_rec = exp_orig_map.get(bf, {})
            field_diffs = {}
            for k_local, k_exp in (
                ("mean_diff", "delta"),
                ("ci_low", "ci_low"),
                ("ci_high", "ci_high"),
                ("raw_p", "raw_p"),
                ("holm_adjusted_p_family_7_per_origin", "holm_adjusted_p"),
            ):
                if k_exp in exp_rec:
                    d_val = abs(float(inf[k_local]) - float(exp_rec[k_exp]))
                    field_diffs[k_exp] = d_val
                    max_abs_diff_outer = max(max_abs_diff_outer, d_val)
                    if d_val > repro_tol:
                        repro_diffs.append({"scope": f"outer:{orig}:{bf}", "field": k_exp, "abs_diff": d_val})
            entry = {
                "scope": "per_origin",
                "origin_date": str(orig),
                "reference_model": "hprr",
                "comparator_model": bf,
                "metric": "ndcg@5",
                "n_units": inf["n_units"],
                "n_multi_origin_customers": 0,
                "mean_diff": inf["mean_diff"],
                "ci_low": inf["ci_low"],
                "ci_high": inf["ci_high"],
                "extreme_count": inf["extreme_count"],
                "p_numerator": inf["p_numerator"],
                "p_denominator": inf["p_denominator"],
                "raw_p": inf["raw_p"],
                "p_min_resolution": inf["p_min_resolution"],
                "holm_adjusted_p_primary_family": float(hp7),
                "holm_family_size": len(orig_infs),
                "holm_family_name": f"per_origin_7_baselines_{orig}",
                "holm_adjusted_p_21_all_origins": None,  # Filled below
                "significant_alpha_0_05": bool(hp7 < alpha),
                "absence_of_significance_is_not_equivalence": True,
                "overlapping_cutoffs_non_independent_note": "Adjacent 4-month horizons overlap by 2-3 months; not independent tests.",
                "max_abs_diff_vs_exported": max(field_diffs.values()) if field_diffs else None,
            }
            per_origin_raw_entries.append(entry)

    # Also compute 21-test Holm across all (origin x 7 baselines) as defined in Mission 03 EXPERIMENTAL_PROTOCOL.md
    if per_origin_raw_entries:
        holm_21 = independent_holm_adjust([e["raw_p"] for e in per_origin_raw_entries])
        for entry, hp21 in zip(per_origin_raw_entries, holm_21):
            entry["holm_adjusted_p_21_all_origins"] = float(hp21)
            paired_rows.append(entry)

    # Multi-origin customer-clustered pooled inference across the 7 baselines
    pooled_infs: list[tuple[str, dict[str, Any]]] = []
    for bf in baseline_fams:
        if bf not in pooled_deltas:
            continue
        res_p = independent_customer_clustered_inference(
            pooled_deltas[bf],
            seed=ctx.statistics_seed,
            bootstrap=ctx.bootstrap_replications,
            permutations=ctx.permutation_replications,
        )
        pooled_infs.append((bf, res_p))

    holm_pooled = independent_holm_adjust([inf["raw_p"] for _, inf in pooled_infs])
    exp_pooled_map = exported_stats.get("multi_origin_customer_clustered_vs_hprr", {})
    for (bf, inf), hp in zip(pooled_infs, holm_pooled):
        exp_rec = exp_pooled_map.get(bf, {})
        field_diffs = {}
        for k_local, k_exp in (
            ("mean_diff", "delta"),
            ("ci_low", "ci_low"),
            ("ci_high", "ci_high"),
            ("raw_p", "raw_p"),
        ):
            if k_exp in exp_rec:
                d_val = abs(float(inf[k_local]) - float(exp_rec[k_exp]))
                field_diffs[k_exp] = d_val
                max_abs_diff_outer = max(max_abs_diff_outer, d_val)
                if d_val > repro_tol:
                    repro_diffs.append({"scope": f"pooled:{bf}", "field": k_exp, "abs_diff": d_val})
        if "holm_adjusted_p" in exp_rec:
            d_val = abs(float(hp) - float(exp_rec["holm_adjusted_p"]))
            field_diffs["holm_adjusted_p"] = d_val
            max_abs_diff_outer = max(max_abs_diff_outer, d_val)
            if d_val > repro_tol:
                repro_diffs.append({"scope": f"pooled:{bf}", "field": "holm_adjusted_p", "abs_diff": d_val})

        paired_rows.append(
            {
                "scope": "multi_origin_customer_clustered",
                "origin_date": ";".join(str(o) for o in ctx.outer_origins),
                "reference_model": "hprr",
                "comparator_model": bf,
                "metric": "ndcg@5",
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
                "holm_adjusted_p_primary_family": float(hp),
                "holm_family_size": len(pooled_infs),
                "holm_family_name": "multi_origin_clustered_7_baselines",
                "holm_adjusted_p_21_all_origins": None,
                "significant_alpha_0_05": bool(hp < alpha),
                "absence_of_significance_is_not_equivalence": True,
                "overlapping_cutoffs_non_independent_note": "Customer-clustered resampling accounts for overlapping users across cutoffs; horizons remain temporally overlapping.",
                "max_abs_diff_vs_exported": max(field_diffs.values()) if field_diffs else None,
            }
        )

    # 3. Load 144 HPRR ablation matrices (16 ablations x 3 origins x 3 seeds)
    ab_by_orig_id: dict[int, dict[str, list[tuple[int, np.ndarray]]]] = {o: {} for o in ctx.outer_origins}
    ablation_matrix_count = 0
    for key, rec in sorted(checkpoints.items()):
        if rec.get("step") != "hprr_ablation":
            continue
        res = rec.get("result", {})
        if "per_user_metrics_sha256" not in res:
            continue
        orig = int(rec["hierarchy"]["origin"])
        ab_id = str(rec["hierarchy"]["config_id"])
        seed = int(rec["hierarchy"]["seed"])
        if orig not in cohorts:
            continue
        arr = ctx.load_working_array(key, str(res["per_user_metrics_sha256"]))
        if arr.shape[0] != len(cohorts[orig]):
            raise AlignmentVerificationError(f"Row count mismatch for ablation {key}.")
        ab_by_orig_id[orig].setdefault(ab_id, []).append((seed, arr[:, ndcg_col]))
        ablation_matrix_count += 1

    ab_cust_avg: dict[int, dict[str, np.ndarray]] = {o: {} for o in ctx.outer_origins}
    ab_order: list[str] = []
    if ctx.search_plan and "hprr_ablations" in ctx.search_plan:
        ab_order = [str(x) for x in ctx.search_plan["hprr_ablations"]]
    else:
        ab_order = sorted({ab_id for mp in ab_by_orig_id.values() for ab_id in mp.keys()})

    for orig in ctx.outer_origins:
        for ab_id, pairs in sorted(ab_by_orig_id[orig].items()):
            pairs_sorted = sorted(pairs, key=lambda x: x[0])
            avg_vec, _ = _aggregate_customer_seeds(
                [v for _, v in pairs_sorted],
                [cohorts[orig] for _ in pairs_sorted],
            )
            ab_cust_avg[orig][ab_id] = avg_vec

    ablation_rows: list[dict[str, Any]] = []
    max_abs_diff_ablation = 0.0
    if all("full" in ab_cust_avg[o] for o in ctx.outer_origins):
        ab_infs: list[tuple[str, dict[str, Any]]] = []
        non_full_ids = [ab for ab in ab_order if ab != "full" and all(ab in ab_cust_avg[o] for o in ctx.outer_origins)]

        # Per-origin ablation paired inference
        per_orig_ab_entries: list[dict[str, Any]] = []
        for orig in ctx.outer_origins:
            f_vec = ab_cust_avg[orig]["full"]
            o_infs = []
            for ab_id in non_full_ids:
                a_vec = ab_cust_avg[orig][ab_id]
                diff = a_vec - f_vec
                inf = independent_paired_inference(
                    diff,
                    seed=ctx.statistics_seed,
                    bootstrap=ctx.bootstrap_replications,
                    permutations=ctx.permutation_replications,
                )
                o_infs.append((ab_id, inf))
            h_o = independent_holm_adjust([inf["raw_p"] for _, inf in o_infs])
            for (ab_id, inf), hp in zip(o_infs, h_o):
                per_orig_ab_entries.append(
                    {
                        "scope": "per_origin",
                        "origin_date": str(orig),
                        "ablation_id": ab_id,
                        "reference_ablation": "full",
                        "direction": "ablation_minus_full",
                        "metric": "ndcg@5",
                        "n_units": inf["n_units"],
                        "n_multi_origin_customers": 0,
                        "mean_diff": inf["mean_diff"],
                        "ci_low": inf["ci_low"],
                        "ci_high": inf["ci_high"],
                        "extreme_count": inf["extreme_count"],
                        "p_numerator": inf["p_numerator"],
                        "p_denominator": inf["p_denominator"],
                        "raw_p": inf["raw_p"],
                        "p_min_resolution": inf["p_min_resolution"],
                        "holm_adjusted_p_primary_family": float(hp),
                        "holm_family_size": len(o_infs),
                        "holm_family_name": f"per_origin_ablations_{len(o_infs)}_{orig}",
                        "holm_adjusted_p_original_12_family": None,
                        "significant_alpha_0_05": bool(hp < alpha),
                        "max_abs_diff_vs_exported": None,
                    }
                )
        ablation_rows.extend(per_orig_ab_entries)

        # Customer-clustered multi-origin ablation inference (exact match to pipeline_runner.py)
        for ab_id in non_full_ids:
            orig_deltas = {}
            for orig in ctx.outer_origins:
                f_vec = ab_cust_avg[orig]["full"]
                a_vec = ab_cust_avg[orig][ab_id]
                orig_deltas[orig] = {cid: float(av - fv) for cid, av, fv in zip(cohorts[orig], a_vec, f_vec)}
            inf = independent_customer_clustered_inference(
                orig_deltas,
                seed=ctx.statistics_seed,
                bootstrap=ctx.bootstrap_replications,
                permutations=ctx.permutation_replications,
            )
            ab_infs.append((ab_id, inf))

        holm_ab_all = independent_holm_adjust([inf["raw_p"] for _, inf in ab_infs])
        # Also compute Holm restricted to original 12 prespecified ablations
        idx_12 = [i for i, (ab_id, _) in enumerate(ab_infs) if ab_id in ORIGINAL_12_PRESPECIFIED_ABLATIONS]
        holm_ab_12_vals = independent_holm_adjust([ab_infs[i][1]["raw_p"] for i in idx_12])
        holm_ab_12_map = {ab_infs[i][0]: float(hp) for i, hp in zip(idx_12, holm_ab_12_vals)}

        for (ab_id, inf), hp in zip(ab_infs, holm_ab_all):
            exp_rec = exported_ab_stats.get(ab_id, {})
            field_diffs = {}
            for k_local, k_exp in (
                ("mean_diff", "delta"),
                ("ci_low", "ci_low"),
                ("ci_high", "ci_high"),
                ("raw_p", "raw_p"),
            ):
                if k_exp in exp_rec:
                    d_val = abs(float(inf[k_local]) - float(exp_rec[k_exp]))
                    field_diffs[k_exp] = d_val
                    max_abs_diff_ablation = max(max_abs_diff_ablation, d_val)
                    if d_val > repro_tol:
                        repro_diffs.append({"scope": f"ablation_pooled:{ab_id}", "field": k_exp, "abs_diff": d_val})
            if "holm_adjusted_p" in exp_rec:
                d_val = abs(float(hp) - float(exp_rec["holm_adjusted_p"]))
                field_diffs["holm_adjusted_p"] = d_val
                max_abs_diff_ablation = max(max_abs_diff_ablation, d_val)
                if d_val > repro_tol:
                    repro_diffs.append({"scope": f"ablation_pooled:{ab_id}", "field": "holm_adjusted_p", "abs_diff": d_val})

            ablation_rows.append(
                {
                    "scope": "multi_origin_customer_clustered",
                    "origin_date": ";".join(str(o) for o in ctx.outer_origins),
                    "ablation_id": ab_id,
                    "reference_ablation": "full",
                    "direction": "ablation_minus_full",
                    "metric": "ndcg@5",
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
                    "holm_adjusted_p_primary_family": float(hp),
                    "holm_family_size": len(ab_infs),
                    "holm_family_name": f"multi_origin_clustered_{len(ab_infs)}_ablations",
                    "holm_adjusted_p_original_12_family": holm_ab_12_map.get(ab_id),
                    "significant_alpha_0_05": bool(hp < alpha),
                    "max_abs_diff_vs_exported": max(field_diffs.values()) if field_diffs else None,
                }
            )

    paired_df = pd.DataFrame(paired_rows)
    ablation_df = pd.DataFrame(ablation_rows)

    report = json_safe(
        {
            "status": "PASS" if not repro_diffs else "FAIL",
            "task": "A03_INDEPENDENT_STATISTICAL_RECALCULATION",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "outer_matrices_loaded": outer_matrix_count,
            "ablation_matrices_loaded": ablation_matrix_count,
            "seeds_aggregated_per_customer_before_inference": list(ctx.fit_seeds),
            "seed_pseudoreplication_prevented": True,
            "statistics_seed": ctx.statistics_seed,
            "bootstrap_replications": ctx.bootstrap_replications,
            "permutation_replications": ctx.permutation_replications,
            "minimum_p_value_resolution": float(1.0 / (ctx.permutation_replications + 1)),
            "reproduction_tolerance": float(repro_tol),
            "outer_reproduction_max_abs_diff": max_abs_diff_outer,
            "ablation_reproduction_max_abs_diff": max_abs_diff_ablation,
            "reproduction_discrepancies": repro_diffs,
            "scientific_interpretation_guardrails": {
                "hprr_vs_gru_non_significance_is_not_equivalence": (
                    "A non-significant two-sided permutation test does not prove statistical equivalence "
                    "between HPRR and GRU; equivalence requires a prespecified equivalence margin (TOST)."
                ),
                "overlapping_outer_cutoffs_not_independent": (
                    "The 4-month horizons from 2015-11-28, 2015-12-28, and 2016-01-28 overlap by 2-3 months "
                    "and share customers; customer-clustered multi-origin pooling accounts for customer overlap "
                    "but does not turn overlapping temporal windows into independent test sets."
                ),
            },
            "outer_seed_variability_summary": outer_seed_summaries,
        }
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_json(out_dir / "STATISTICAL_REPRODUCTION_REPORT.json", report)
        atomic_write_csv(out_dir / "PAIRED_COMPARISONS.csv", paired_df)
        atomic_write_csv(out_dir / "ABLATION_STATISTICS.csv", ablation_df)

    return {
        "report": report,
        "paired_df": paired_df,
        "ablation_df": ablation_df,
    }
