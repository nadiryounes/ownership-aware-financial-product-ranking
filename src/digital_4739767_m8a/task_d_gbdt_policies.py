"""Mission 08-A — Task D: Diversification & policy factorial on verified Ownership-History GBDT scores (zero retraining)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import aggregate_metrics, evaluate_vectorized
from digital_4739767_m4.orchestrator import atomic_write_json, sha256_file
from digital_4739767_m4.policies import (
    align_products_to_catalog,
    apply_mc_nba_policy,
    apply_mmr_policy,
    build_age_eligibility_mask,
    extract_pareto_frontier,
)
from digital_4739767_m7c.a08_mcnba_factorial import (
    FACTORIAL_CATEGORY_CAPS,
    FACTORIAL_REGIMES,
    FACTORIAL_VALUE_WEIGHTS,
    MMR_LAMBDAS,
    _compute_category_and_violation_diagnostics,
)

from .common import (
    K5_CONSISTENCY_TOL,
    AlignmentVerificationError,
    B01ArtifactLoader,
    K5ConsistencyGateError,
    PrimaryRunContext,
    assert_disjoint_path,
    atomic_write_csv,
    json_safe,
)

SECONDARY_ANALYSIS_ROLE = "secondary_post_primary_policy_analysis_ownership_history_gbdt"
NO_POSTERIORI_WINNER_NOTE = (
    "Descriptive secondary factorial on ownership_history_gbdt (ownership_gbdt_14); "
    "distinct from published HPRR policy results; no single policy is selected a posteriori on outer cutoffs."
)

OWNERSHIP_GBDT_POLICY_COLUMNS: list[str] = [
    "base_model_family",
    "base_configuration_id",
    "analysis_role",
    "distinct_from_published_hprr_mcnba",
    "no_outer_winner_selected",
    "policy",
    "policy_label",
    "eligibility_regime",
    "value_weight",
    "soft_category_cap",
    "mmr_lambda",
    "origin_date",
    "seed",
    "aggregation_level",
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
    "eligibility_violations",
    "mean_distinct_categories",
    "variety_normalized_by_5",
    "total_recommended_slots",
    "category_slot_counts_json",
    "category_slot_shares_json",
    "pure_relevance_k5_reconcil_diff",
    "synthetic_policy_params_disclaimer",
    "execution_status",
]

OWNERSHIP_GBDT_PARETO_COLUMNS: list[str] = [
    "base_model_family",
    "base_configuration_id",
    "analysis_role",
    "distinct_from_published_hprr_mcnba",
    "pareto_dimension",
    "pareto_objectives",
    "origin_date",
    "eligibility_regime",
    "policy",
    "policy_label",
    "value_weight",
    "soft_category_cap",
    "mmr_lambda",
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
    "eligibility_violations",
    "mean_distinct_categories",
    "variety_normalized_by_5",
    "outer_selection_prohibited_note",
    "execution_status",
]


def _classify_policy_label(policy: str, vw: float | None, cap: int | None, lam: float | None) -> str:
    if policy == "mmr":
        return f"mmr_lambda_{lam:.2f}"
    if vw is not None and abs(float(vw)) <= 1e-12 and cap is None:
        return "pure_relevance_ranking"
    cap_s = "nocap" if cap is None else f"cap{int(cap)}"
    return f"mc_nba_vw{float(vw):.2f}_{cap_s}"


def run_task_d_gbdt_policies(
    ctx: PrimaryRunContext,
    task_a_k5_report_path: Path,
    private_scores_dir: Path,
    output_dir: Path | None = None,
    *,
    b01_loader: B01ArtifactLoader | None = None,
    protected_paths: list[Path | None] | None = None,
    k5_tol: float = K5_CONSISTENCY_TOL,
) -> dict[str, Any]:
    """Apply the exact Mission 07-C A08 factorial + MMR grid to the 9 K=5-verified ownership_gbdt_14 score matrices."""
    if ctx.products_df is None:
        raise RuntimeError("Task D requires products_df for categories, synthetic margins/costs, and age rules.")

    if output_dir is not None:
        prot = list(protected_paths or []) + [ctx.primary_run_dir, ctx.cache_reader.cache_dir]
        if b01_loader is not None:
            prot.append(b01_loader.b01_run_dir)
        assert_disjoint_path(Path(output_dir), prot, label="task_d_output_dir")

    rep_path = Path(task_a_k5_report_path).resolve()
    if not rep_path.is_file():
        raise FileNotFoundError(f"Task D requires Task A B01_K5_CONSISTENCY_REPORT.json: {rep_path}")
    k5_rep = json.loads(rep_path.read_text(encoding="utf-8"))
    if k5_rep.get("status") != "PASS" or not k5_rep.get("all_k5_gates_passed"):
        raise K5ConsistencyGateError(
            f"Refusing Task D: Task A B01_K5_CONSISTENCY_REPORT.json status is {k5_rep.get('status')!r} (must be PASS)."
        )

    score_index: dict[tuple[int, int], dict[str, Any]] = {}
    for chk in k5_rep.get("per_run_checks", []):
        if not chk.get("k5_consistency_gate_passed"):
            raise K5ConsistencyGateError(f"Refusing Task D: failing K=5 check in report for {chk.get('origin_date')}/{chk.get('seed')}.")
        score_index[(int(chk["origin_date"]), int(chk["seed"]))] = chk

    priv_dir = Path(private_scores_dir).resolve()
    products_aligned = align_products_to_catalog(ctx.products_df, ctx.product_ids)
    category_names = products_aligned["category"].astype(str).to_numpy()
    category_codes = pd.Categorical(products_aligned["category"].astype(str)).codes.astype(np.int32)
    n_items = len(ctx.product_ids)

    per_eval_rows: list[dict[str, Any]] = []
    pure_rel_checks: list[dict[str, Any]] = []
    max_pure_rel_diff = 0.0
    mcnba_eval_count = 0
    mmr_eval_count = 0

    for orig in ctx.outer_origins:
        bundle = ctx.get_bundle(orig)
        outcomes = ctx.get_outcomes(orig)
        coh = ctx.get_cohort(orig)
        exp_coh_sha = ctx.get_expected_cohort_sha256(orig) or coh.cohort_sha256
        if coh.cohort_sha256 != exp_coh_sha:
            raise AlignmentVerificationError(f"Task D cohort_sha256 mismatch at origin {orig}.")

        c_idx = coh.selected_user_indices
        elig_own = bundle.eligible_candidates[c_idx]
        truth = outcomes.corrected_targets[c_idx]
        uncensored = outcomes.uncensored_mask[c_idx]
        prof_sub = bundle.profiles.iloc[c_idx].reset_index(drop=True)
        elig_age = elig_own & build_age_eligibility_mask(prof_sub, products_aligned)

        for seed in ctx.fit_seeds:
            if (orig, seed) not in score_index:
                raise AlignmentVerificationError(f"Task A K=5 report missing verified score entry for ({orig}, {seed}).")
            chk = score_index[(orig, seed)]
            if str(chk.get("cohort_sha256", "")) != exp_coh_sha:
                raise AlignmentVerificationError(f"Score entry cohort_sha256 mismatch for ({orig}, {seed}).")

            s_path = priv_dir / str(chk["private_score_matrix_filename"])
            if not s_path.is_file():
                raise FileNotFoundError(f"Missing Task A private score matrix: {s_path}")
            actual_sha = sha256_file(s_path)
            if actual_sha != str(chk["private_score_matrix_sha256"]):
                raise AlignmentVerificationError(
                    f"SHA-256 mismatch on Task A score matrix {s_path.name}: expected={chk['private_score_matrix_sha256']}, actual={actual_sha}."
                )
            scores_mat = np.asarray(np.load(s_path, allow_pickle=False), dtype=np.float64)
            if scores_mat.shape != (len(c_idx), n_items) or not np.isfinite(scores_mat).all():
                raise AlignmentVerificationError(
                    f"Invalid Task A score matrix shape/finiteness for ({orig}, {seed}): {scores_mat.shape}."
                )

            pu_b01_ref = None
            if b01_loader is not None:
                pu_b01_ref, _ = b01_loader.load_verified_k5_per_user_matrix(
                    orig,
                    seed,
                    expected_cohort_sha256=exp_coh_sha,
                    expected_n_users=len(c_idx),
                )

            for regime_name, age_flag in FACTORIAL_REGIMES:
                regime_elig = elig_age if age_flag else elig_own
                elig_union_items = int(regime_elig.any(axis=0).sum())

                # 1. MC-NBA 5 x 4 factorial (includes pure relevance ranking at vw=0.0, cap=None)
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
                                f"Eligibility violation in ownership_history_gbdt MC-NBA ({orig}/{seed}/{regime_name}/vw={vw}/cap={cap})."
                            )

                        pure_diff = None
                        if regime_name == "ownership_only" and abs(float(vw)) <= 1e-12 and cap is None and pu_b01_ref is not None:
                            pure_diff = float(np.max(np.abs(pu - pu_b01_ref)))
                            max_pure_rel_diff = max(max_pure_rel_diff, pure_diff)
                            pure_rel_checks.append(
                                {
                                    "origin_date": int(orig),
                                    "seed": int(seed),
                                    "max_abs_diff": pure_diff,
                                    "within_tol": bool(pure_diff <= float(k5_tol)),
                                }
                            )
                            if pure_diff > float(k5_tol):
                                raise K5ConsistencyGateError(
                                    f"Pure relevance ranking (vw=0, no cap) diverged from B01 K=5 by {pure_diff:.3e} for ({orig}, {seed})."
                                )

                        valid_recs = pout.recommendations[pout.recommendations >= 0]
                        cov_elig_union = (
                            float(len(np.unique(valid_recs)) / elig_union_items)
                            if (len(valid_recs) and elig_union_items > 0)
                            else 0.0
                        )
                        per_eval_rows.append(
                            {
                                "base_model_family": "ownership_history_gbdt",
                                "base_configuration_id": "ownership_gbdt_14",
                                "analysis_role": SECONDARY_ANALYSIS_ROLE,
                                "distinct_from_published_hprr_mcnba": True,
                                "no_outer_winner_selected": True,
                                "policy": "mc_nba",
                                "policy_label": _classify_policy_label("mc_nba", vw, cap, None),
                                "eligibility_regime": regime_name,
                                "value_weight": float(vw),
                                "soft_category_cap": "none" if cap is None else str(int(cap)),
                                "mmr_lambda": None,
                                "origin_date": str(orig),
                                "seed": str(seed),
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
                                "pure_relevance_k5_reconcil_diff": pure_diff,
                                "synthetic_policy_params_disclaimer": True,
                                "execution_status": "COMPLETED",
                                **cat_diag,
                            }
                        )
                        mcnba_eval_count += 1

                # 2. MMR 5-lambda grid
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
                        raise AssertionError(
                            f"Eligibility violation in ownership_history_gbdt MMR ({orig}/{seed}/{regime_name}/lam={lam})."
                        )
                    valid_recs = pout.recommendations[pout.recommendations >= 0]
                    cov_elig_union = (
                        float(len(np.unique(valid_recs)) / elig_union_items)
                        if (len(valid_recs) and elig_union_items > 0)
                        else 0.0
                    )
                    per_eval_rows.append(
                        {
                            "base_model_family": "ownership_history_gbdt",
                            "base_configuration_id": "ownership_gbdt_14",
                            "analysis_role": SECONDARY_ANALYSIS_ROLE,
                            "distinct_from_published_hprr_mcnba": True,
                            "no_outer_winner_selected": True,
                            "policy": "mmr",
                            "policy_label": _classify_policy_label("mmr", None, None, lam),
                            "eligibility_regime": regime_name,
                            "value_weight": None,
                            "soft_category_cap": "none",
                            "mmr_lambda": float(lam),
                            "origin_date": str(orig),
                            "seed": str(seed),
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
                            "pure_relevance_k5_reconcil_diff": None,
                            "synthetic_policy_params_disclaimer": True,
                            "execution_status": "COMPLETED",
                            **cat_diag,
                        }
                    )
                    mmr_eval_count += 1

    per_seed_df = pd.DataFrame(per_eval_rows)[OWNERSHIP_GBDT_POLICY_COLUMNS]

    # Seed-averaged per-origin and pooled-3-origin descriptive summaries
    num_cols = [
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
        "eligibility_violations",
        "mean_distinct_categories",
        "variety_normalized_by_5",
        "total_recommended_slots",
    ]
    key_cols = ["policy", "policy_label", "eligibility_regime", "value_weight", "soft_category_cap", "mmr_lambda"]

    per_origin_avg = per_seed_df.groupby(["origin_date", *key_cols], dropna=False, as_index=False)[num_cols].mean()
    per_origin_avg["base_model_family"] = "ownership_history_gbdt"
    per_origin_avg["base_configuration_id"] = "ownership_gbdt_14"
    per_origin_avg["analysis_role"] = SECONDARY_ANALYSIS_ROLE
    per_origin_avg["distinct_from_published_hprr_mcnba"] = True
    per_origin_avg["no_outer_winner_selected"] = True
    per_origin_avg["seed"] = f"mean_{len(ctx.fit_seeds)}_seeds"
    per_origin_avg["aggregation_level"] = "seed_mean"
    per_origin_avg["category_slot_counts_json"] = None
    per_origin_avg["category_slot_shares_json"] = None
    per_origin_avg["pure_relevance_k5_reconcil_diff"] = None
    per_origin_avg["synthetic_policy_params_disclaimer"] = True
    per_origin_avg["execution_status"] = "COMPLETED"

    pooled_avg = per_origin_avg.groupby(key_cols, dropna=False, as_index=False)[num_cols].mean()
    pooled_avg["origin_date"] = "pooled_3_origins"
    pooled_avg["base_model_family"] = "ownership_history_gbdt"
    pooled_avg["base_configuration_id"] = "ownership_gbdt_14"
    pooled_avg["analysis_role"] = SECONDARY_ANALYSIS_ROLE
    pooled_avg["distinct_from_published_hprr_mcnba"] = True
    pooled_avg["no_outer_winner_selected"] = True
    pooled_avg["seed"] = f"mean_{len(ctx.fit_seeds)}_seeds"
    pooled_avg["aggregation_level"] = "pooled_3_origins_mean"
    pooled_avg["category_slot_counts_json"] = None
    pooled_avg["category_slot_shares_json"] = None
    pooled_avg["pure_relevance_k5_reconcil_diff"] = None
    pooled_avg["synthetic_policy_params_disclaimer"] = True
    pooled_avg["execution_status"] = "COMPLETED"

    full_policy_rows = (
        per_seed_df[OWNERSHIP_GBDT_POLICY_COLUMNS].to_dict(orient="records")
        + per_origin_avg[OWNERSHIP_GBDT_POLICY_COLUMNS].to_dict(orient="records")
        + pooled_avg[OWNERSHIP_GBDT_POLICY_COLUMNS].to_dict(orient="records")
    )
    full_policy_df = pd.DataFrame(full_policy_rows, columns=OWNERSHIP_GBDT_POLICY_COLUMNS)

    # Extract 2D (ndcg@5, ncv@5) and 3D (ndcg@5, ncv@5, coverage) Pareto fronts descriptively
    combined_avg = pd.concat([per_origin_avg, pooled_avg], ignore_index=True)
    pareto_frames: list[pd.DataFrame] = []
    for (orig_label, regime_name), grp in combined_avg.groupby(["origin_date", "eligibility_regime"], sort=True):
        for dim_label, obj_cols in (
            ("2D", ("ndcg@5", "ncv@5")),
            ("3D", ("ndcg@5", "ncv@5", "coverage")),
        ):
            pf = extract_pareto_frontier(grp, maximize_cols=obj_cols)
            pf["pareto_dimension"] = dim_label
            pf["pareto_objectives"] = ";".join(obj_cols)
            pf["outer_selection_prohibited_note"] = NO_POSTERIORI_WINNER_NOTE
            pareto_frames.append(pf[OWNERSHIP_GBDT_PARETO_COLUMNS])

    pareto_df = (
        pd.concat(pareto_frames, ignore_index=True)[OWNERSHIP_GBDT_PARETO_COLUMNS]
        if pareto_frames
        else pd.DataFrame(columns=OWNERSHIP_GBDT_PARETO_COLUMNS)
    )

    summary = json_safe(
        {
            "status": "PASS",
            "mission": "08-A",
            "task": "TaskD_OWNERSHIP_GBDT_POLICIES_AND_PARETO",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_model_family": "ownership_history_gbdt",
            "base_configuration_id": "ownership_gbdt_14",
            "analysis_role": SECONDARY_ANALYSIS_ROLE,
            "distinct_from_published_hprr_mcnba": True,
            "retraining_performed": False,
            "no_outer_winner_selected": True,
            "mcnba_evaluations_completed": int(mcnba_eval_count),
            "mmr_evaluations_completed": int(mmr_eval_count),
            "total_per_seed_policy_evaluations": int(mcnba_eval_count + mmr_eval_count),
            "pareto_2d_points_total": int((pareto_df["pareto_dimension"] == "2D").sum()),
            "pareto_3d_points_total": int((pareto_df["pareto_dimension"] == "3D").sum()),
            "total_eligibility_violations": int(per_seed_df["eligibility_violations"].sum()),
            "max_short_list_count": int(per_seed_df["short_list_count"].max()),
            "max_empty_list_count": int(per_seed_df["empty_list_count"].max()),
            "max_filled_after_cap_count": int(per_seed_df["filled_after_cap_count"].max()),
            "pure_relevance_k5_reconciliation": {
                "checked_runs": len(pure_rel_checks),
                "max_abs_diff": max_pure_rel_diff,
                "tolerance": float(k5_tol),
                "all_within_tolerance": all(c["within_tol"] for c in pure_rel_checks),
            },
            "synthetic_parameters_disclaimer": (
                "Economic weights, contact costs, and min/max age rules come from products.csv and are synthetic "
                "experimental parameters, not operational Santander banking policies."
            ),
        }
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        atomic_write_csv(out_p / "OWNERSHIP_GBDT_POLICY_RESULTS.csv", full_policy_df)
        atomic_write_csv(out_p / "OWNERSHIP_GBDT_PARETO_FRONT.csv", pareto_df)
        atomic_write_json(out_p / "OWNERSHIP_GBDT_POLICY_SUMMARY.json", summary)

    return {
        "policy_df": full_policy_df,
        "pareto_df": pareto_df,
        "summary": summary,
    }
