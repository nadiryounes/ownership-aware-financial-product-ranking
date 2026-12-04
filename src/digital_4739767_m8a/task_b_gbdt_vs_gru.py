"""Mission 08-A — Task B: Complementary paired statistical comparison of Ownership-History GBDT vs GRU (zero retraining)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS
from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m7c.a03_statistical_repro import (
    _aggregate_customer_seeds,
    independent_customer_clustered_inference,
    independent_holm_adjust,
    independent_paired_inference,
)

from .common import (
    AlignmentVerificationError,
    B01ArtifactLoader,
    PrimaryRunContext,
    assert_disjoint_path,
    atomic_write_csv,
    json_safe,
)

TASK_B_COMPARISON_COLUMNS: list[str] = [
    "analysis_role",
    "prior_mission_statistics_modified",
    "scope",
    "origin_date",
    "model_a",
    "model_a_configuration_id",
    "model_b",
    "model_b_configuration_id",
    "direction",
    "metric",
    "n_units",
    "n_multi_origin_customers",
    "origin_weighting",
    "seeds_aggregated_before_inference",
    "model_a_mean",
    "model_b_mean",
    "mean_diff",
    "ci_low",
    "ci_high",
    "bootstrap_replications",
    "permutation_replications",
    "extreme_count",
    "p_numerator",
    "p_denominator",
    "raw_p",
    "p_min_resolution",
    "holm_family_3_comparators_name",
    "holm_family_3_comparators_size",
    "holm_adjusted_p_family_3_comparators",
    "holm_family_gru_only_name",
    "holm_family_gru_only_size",
    "holm_adjusted_p_gru_only",
    "significant_alpha_0_05_family_3",
    "significant_alpha_0_05_gru_only",
    "absence_of_significance_is_not_equivalence",
    "overlapping_cutoffs_non_independent_note",
    "execution_status",
]


def run_task_b_gbdt_vs_gru(
    ctx: PrimaryRunContext,
    b01_loader: B01ArtifactLoader,
    output_dir: Path | None = None,
    *,
    protected_paths: list[Path | None] | None = None,
    complementary_comparators: tuple[str, ...] = ("sequential_gru", "hprr", "gradient_boosting"),
    alpha: float = 0.05,
    prior_repro_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compare ownership_history_gbdt vs sequential_gru (plus explicit 3-comparator Holm family) with zero retraining."""
    if output_dir is not None:
        prot = list(protected_paths or []) + [ctx.primary_run_dir, ctx.cache_reader.cache_dir, b01_loader.b01_run_dir]
        assert_disjoint_path(Path(output_dir), prot, label="task_b_output_dir")

    if "sequential_gru" not in complementary_comparators:
        raise ValueError("Task B requires 'sequential_gru' in complementary_comparators.")

    ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")
    checkpoints = ctx.load_all_checkpoints()

    # Index primary_run outer_eval checkpoints by (family, origin, seed)
    outer_ckpts: dict[tuple[str, int, int], tuple[str, dict[str, Any]]] = {}
    for key, rec in sorted(checkpoints.items()):
        if rec.get("step") != "outer_eval":
            continue
        hier = rec.get("hierarchy", {})
        outer_ckpts[(str(hier["family"]), int(hier["origin"]), int(hier["seed"]))] = (key, rec)

    # Verify cohorts and load B01 + comparator K=5 per-user arrays (read-only!)
    cohorts_cids: dict[int, tuple[str, ...]] = {}
    b01_cust_avg: dict[int, np.ndarray] = {}
    b01_seed_info: dict[str, Any] = {}
    comp_cust_avg: dict[str, dict[int, np.ndarray]] = {f: {} for f in complementary_comparators}
    comp_cfg_ids: dict[str, str] = {}
    verified_matrices_log: list[dict[str, Any]] = []

    for orig in ctx.outer_origins:
        coh = ctx.get_cohort(orig)
        exp_coh_sha = ctx.get_expected_cohort_sha256(orig) or coh.cohort_sha256
        if coh.cohort_sha256 != exp_coh_sha:
            raise AlignmentVerificationError(
                f"Task B cohort_sha256 mismatch at origin {orig}: actual={coh.cohort_sha256}, expected={exp_coh_sha}."
            )
        cohorts_cids[orig] = coh.selected_customer_ids
        n_u = len(coh.selected_customer_ids)

        b01_vecs: list[np.ndarray] = []
        for seed in ctx.fit_seeds:
            arr_b01, meta_b01 = b01_loader.load_verified_k5_per_user_matrix(
                orig,
                seed,
                expected_cohort_sha256=exp_coh_sha,
                expected_n_users=n_u,
            )
            b01_vecs.append(arr_b01[:, ndcg_col])
            verified_matrices_log.append(
                {
                    "family": "ownership_history_gbdt",
                    "origin_date": int(orig),
                    "seed": int(seed),
                    "sha256": meta_b01["npy_sha256"],
                    "cohort_sha256": meta_b01["cohort_sha256"],
                }
            )
        avg_b01, s_sum = _aggregate_customer_seeds(b01_vecs, [coh.selected_customer_ids for _ in b01_vecs])
        b01_cust_avg[orig] = avg_b01
        b01_seed_info[str(orig)] = s_sum

        for comp_fam in complementary_comparators:
            c_vecs: list[np.ndarray] = []
            for seed in ctx.fit_seeds:
                entry = outer_ckpts.get((comp_fam, orig, seed))
                if entry is None:
                    if comp_fam == "sequential_gru":
                        raise AlignmentVerificationError(
                            f"Missing primary_run outer_eval checkpoint for sequential_gru ({orig}, {seed})."
                        )
                    c_vecs = []
                    break
                k_m, r_m = entry
                res_m = r_m.get("result", {})
                if res_m.get("status") != "TRAINED" or "per_user_metrics_sha256" not in res_m:
                    raise AlignmentVerificationError(
                        f"Comparator {comp_fam} ({orig}, {seed}) is not TRAINED or lacks per_user_metrics_sha256."
                    )
                if res_m.get("cohort_sha256") != exp_coh_sha:
                    raise AlignmentVerificationError(
                        f"Comparator {comp_fam} ({orig}, {seed}) cohort_sha256 mismatch: {res_m.get('cohort_sha256')} vs {exp_coh_sha}."
                    )
                arr_c = ctx.load_working_array(k_m, str(res_m["per_user_metrics_sha256"]))
                if arr_c.shape[0] != n_u:
                    raise AlignmentVerificationError(
                        f"Comparator {comp_fam} ({orig}, {seed}) row count mismatch: {arr_c.shape[0]} vs {n_u}."
                    )
                comp_cfg_ids[comp_fam] = str(res_m.get("configuration_id", r_m.get("hierarchy", {}).get("config_id", "")))
                c_vecs.append(arr_c[:, ndcg_col])
                verified_matrices_log.append(
                    {
                        "family": comp_fam,
                        "origin_date": int(orig),
                        "seed": int(seed),
                        "sha256": str(res_m["per_user_metrics_sha256"]),
                        "cohort_sha256": str(res_m["cohort_sha256"]),
                    }
                )
            if len(c_vecs) == len(ctx.fit_seeds):
                avg_c, _ = _aggregate_customer_seeds(c_vecs, [coh.selected_customer_ids for _ in c_vecs])
                comp_cust_avg[comp_fam][orig] = avg_c

    active_comparators = [f for f in complementary_comparators if len(comp_cust_avg[f]) == len(ctx.outer_origins)]
    if "sequential_gru" not in active_comparators:
        raise AlignmentVerificationError("sequential_gru could not be aligned across all outer origins.")

    seeds_str = ";".join(str(int(s)) for s in ctx.fit_seeds)
    fam3_name = "complementary_3_comparators_" + "_".join(active_comparators)
    rows: list[dict[str, Any]] = []

    # 1. Per-origin paired inference
    per_origin_gru_entries: list[dict[str, Any]] = []
    pooled_deltas: dict[str, dict[int, dict[str, float]]] = {}

    for orig in ctx.outer_origins:
        cids = cohorts_cids[orig]
        v_b01 = b01_cust_avg[orig]
        orig_infs: list[tuple[str, dict[str, Any], float, float]] = []
        for comp_fam in active_comparators:
            v_c = comp_cust_avg[comp_fam][orig]
            diff = v_b01 - v_c
            pooled_deltas.setdefault(comp_fam, {})[orig] = {cid: float(dv) for cid, dv in zip(cids, diff)}
            inf = independent_paired_inference(
                diff,
                seed=ctx.statistics_seed,
                bootstrap=ctx.bootstrap_replications,
                permutations=ctx.permutation_replications,
            )
            orig_infs.append((comp_fam, inf, float(v_b01.mean()), float(v_c.mean())))

        holm_orig_3 = independent_holm_adjust([inf["raw_p"] for _, inf, _, _ in orig_infs])
        for (comp_fam, inf, ma, mb), hp3 in zip(orig_infs, holm_orig_3):
            row = {
                "analysis_role": (
                    "complementary_post_primary_analysis"
                    if comp_fam == "sequential_gru"
                    else "complementary_family_reference_unchanged_from_m07c_b01"
                ),
                "prior_mission_statistics_modified": False,
                "scope": "per_origin",
                "origin_date": str(orig),
                "model_a": "ownership_history_gbdt",
                "model_a_configuration_id": b01_loader.expected_config_id,
                "model_b": comp_fam,
                "model_b_configuration_id": comp_cfg_ids.get(comp_fam, ""),
                "direction": "ownership_history_gbdt_minus_comparator",
                "metric": "ndcg@5",
                "n_units": int(inf["n_units"]),
                "n_multi_origin_customers": 0,
                "origin_weighting": "single_origin",
                "seeds_aggregated_before_inference": seeds_str,
                "model_a_mean": ma,
                "model_b_mean": mb,
                "mean_diff": float(inf["mean_diff"]),
                "ci_low": float(inf["ci_low"]),
                "ci_high": float(inf["ci_high"]),
                "bootstrap_replications": int(ctx.bootstrap_replications),
                "permutation_replications": int(ctx.permutation_replications),
                "extreme_count": int(inf["extreme_count"]),
                "p_numerator": int(inf["p_numerator"]),
                "p_denominator": int(inf["p_denominator"]),
                "raw_p": float(inf["raw_p"]),
                "p_min_resolution": float(inf["p_min_resolution"]),
                "holm_family_3_comparators_name": f"{fam3_name}_orig_{orig}",
                "holm_family_3_comparators_size": len(orig_infs),
                "holm_adjusted_p_family_3_comparators": float(hp3),
                "holm_family_gru_only_name": "gru_only_3_outer_origins" if comp_fam == "sequential_gru" else None,
                "holm_family_gru_only_size": len(ctx.outer_origins) if comp_fam == "sequential_gru" else None,
                "holm_adjusted_p_gru_only": None,
                "significant_alpha_0_05_family_3": bool(hp3 < alpha),
                "significant_alpha_0_05_gru_only": None,
                "absence_of_significance_is_not_equivalence": True,
                "overlapping_cutoffs_non_independent_note": (
                    "Adjacent 4-month horizons overlap by 2-3 months; per-origin tests are not independent."
                ),
                "execution_status": "COMPLETED",
            }
            rows.append(row)
            if comp_fam == "sequential_gru":
                per_origin_gru_entries.append(row)

    # Apply Holm across the 3 origins for GRU-only per-origin rows
    if per_origin_gru_entries:
        holm_gru_3o = independent_holm_adjust([r["raw_p"] for r in per_origin_gru_entries])
        for row, hp_g in zip(per_origin_gru_entries, holm_gru_3o):
            row["holm_adjusted_p_gru_only"] = float(hp_g)
            row["significant_alpha_0_05_gru_only"] = bool(hp_g < alpha)

    # 2. Multi-origin customer-clustered pooled inference (equal origin weight)
    pooled_infs: list[tuple[str, dict[str, Any], float, float]] = []
    for comp_fam in active_comparators:
        inf_p = independent_customer_clustered_inference(
            pooled_deltas[comp_fam],
            seed=ctx.statistics_seed,
            bootstrap=ctx.bootstrap_replications,
            permutations=ctx.permutation_replications,
        )
        mean_a = float(np.mean([b01_cust_avg[o].mean() for o in ctx.outer_origins]))
        mean_b = float(np.mean([comp_cust_avg[comp_fam][o].mean() for o in ctx.outer_origins]))
        pooled_infs.append((comp_fam, inf_p, mean_a, mean_b))

    holm_pooled_3 = independent_holm_adjust([inf["raw_p"] for _, inf, _, _ in pooled_infs])
    for (comp_fam, inf_p, mean_a, mean_b), hp3 in zip(pooled_infs, holm_pooled_3):
        is_gru = comp_fam == "sequential_gru"
        hp_gru = float(inf_p["raw_p"]) if is_gru else None
        rows.append(
            {
                "analysis_role": (
                    "complementary_post_primary_analysis"
                    if is_gru
                    else "complementary_family_reference_unchanged_from_m07c_b01"
                ),
                "prior_mission_statistics_modified": False,
                "scope": "multi_origin_customer_clustered",
                "origin_date": ";".join(str(o) for o in ctx.outer_origins),
                "model_a": "ownership_history_gbdt",
                "model_a_configuration_id": b01_loader.expected_config_id,
                "model_b": comp_fam,
                "model_b_configuration_id": comp_cfg_ids.get(comp_fam, ""),
                "direction": "ownership_history_gbdt_minus_comparator",
                "metric": "ndcg@5",
                "n_units": int(inf_p["n_unique_customers"]),
                "n_multi_origin_customers": int(inf_p["n_multi_origin_customers"]),
                "origin_weighting": "equal_origin_weight",
                "seeds_aggregated_before_inference": seeds_str,
                "model_a_mean": mean_a,
                "model_b_mean": mean_b,
                "mean_diff": float(inf_p["mean_diff"]),
                "ci_low": float(inf_p["ci_low"]),
                "ci_high": float(inf_p["ci_high"]),
                "bootstrap_replications": int(ctx.bootstrap_replications),
                "permutation_replications": int(ctx.permutation_replications),
                "extreme_count": int(inf_p["extreme_count"]),
                "p_numerator": int(inf_p["p_numerator"]),
                "p_denominator": int(inf_p["p_denominator"]),
                "raw_p": float(inf_p["raw_p"]),
                "p_min_resolution": float(inf_p["p_min_resolution"]),
                "holm_family_3_comparators_name": f"{fam3_name}_multi_origin_clustered",
                "holm_family_3_comparators_size": len(pooled_infs),
                "holm_adjusted_p_family_3_comparators": float(hp3),
                "holm_family_gru_only_name": "gru_only_standalone_m1" if is_gru else None,
                "holm_family_gru_only_size": 1 if is_gru else None,
                "holm_adjusted_p_gru_only": hp_gru,
                "significant_alpha_0_05_family_3": bool(hp3 < alpha),
                "significant_alpha_0_05_gru_only": bool(hp_gru < alpha) if hp_gru is not None else None,
                "absence_of_significance_is_not_equivalence": True,
                "overlapping_cutoffs_non_independent_note": (
                    "Customer-clustered resampling accounts for overlapping users across cutoffs; "
                    "4-month horizons remain temporally overlapping."
                ),
                "execution_status": "COMPLETED",
            }
        )

    comp_df = pd.DataFrame(rows)[TASK_B_COMPARISON_COLUMNS]

    # Cross-check parity with Mission 07-C B01_OWNERSHIP_GBDT_PAIRED_COMPARISONS.csv (read-only sanity check)
    prior_b01_csv = b01_loader.b01_run_dir / "B01_OWNERSHIP_GBDT_PAIRED_COMPARISONS.csv"
    prior_repro = {"checked": False, "max_abs_diff": None, "within_tol": None}
    if prior_b01_csv.is_file():
        prior_df = pd.read_csv(prior_b01_csv)
        max_d = 0.0
        n_checked = 0
        for _, prow in prior_df.iterrows():
            m_b = str(prow["model_b"])
            sc = str(prow["scope"])
            od = str(prow["origin_date"])
            match = comp_df.loc[
                (comp_df["model_b"] == m_b) & (comp_df["scope"] == sc) & (comp_df["origin_date"] == od)
            ]
            if not match.empty:
                mrow = match.iloc[0]
                for col in ("mean_diff", "ci_low", "ci_high", "raw_p"):
                    d = abs(float(mrow[col]) - float(prow[col]))
                    max_d = max(max_d, d)
                n_checked += 1
        prior_repro = {
            "checked": n_checked > 0,
            "rows_cross_checked": n_checked,
            "max_abs_diff": max_d,
            "within_tol": bool(max_d <= prior_repro_tol),
        }
        if n_checked > 0 and max_d > prior_repro_tol:
            raise AssertionError(
                f"Task B statistical conventions diverged from Mission 07-C B01 by {max_d:.3e} (> {prior_repro_tol:.3e})."
            )

    gru_pooled_row = comp_df.loc[
        (comp_df["model_b"] == "sequential_gru") & (comp_df["scope"] == "multi_origin_customer_clustered")
    ].iloc[0].to_dict()

    summary = json_safe(
        {
            "status": "PASS",
            "mission": "08-A",
            "task": "TaskB_OWNERSHIP_GBDT_VS_GRU",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "analysis_role": "complementary_post_primary_analysis",
            "retraining_performed": False,
            "prior_mission_statistics_modified": False,
            "statistics_seed": int(ctx.statistics_seed),
            "bootstrap_replications": int(ctx.bootstrap_replications),
            "permutation_replications": int(ctx.permutation_replications),
            "p_min_resolution": float(1.0 / (ctx.permutation_replications + 1)),
            "origin_weighting": "equal_origin_weight",
            "seeds_aggregated_before_inference": [int(s) for s in ctx.fit_seeds],
            "active_comparators_in_complementary_holm_family": active_comparators,
            "prior_m07c_b01_parity_check": prior_repro,
            "pooled_ownership_gbdt_vs_gru": gru_pooled_row,
            "verified_input_matrices_count": len(verified_matrices_log),
            "verified_input_matrices": verified_matrices_log,
            "b01_seed_summary_by_origin": b01_seed_info,
        }
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        atomic_write_csv(out_p / "OWNERSHIP_GBDT_GRU_COMPARISON.csv", comp_df)
        atomic_write_json(out_p / "OWNERSHIP_GBDT_GRU_COMPARISON_SUMMARY.json", summary)

    return {
        "comparison_df": comp_df,
        "summary": summary,
    }
