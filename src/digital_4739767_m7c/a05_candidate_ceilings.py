"""LOT A — A05: Eligible candidate distributions and theoretical Precision@5 / Precision@7 ceilings (Section 9)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS
from digital_4739767_m4.policies import align_products_to_catalog, build_age_eligibility_mask

from .common import AlignmentVerificationError, PrimaryRunContext, atomic_write_csv


def compute_candidate_distribution_stats(candidate_counts: np.ndarray) -> dict[str, Any]:
    c = np.asarray(candidate_counts, dtype=np.int64)
    n = int(len(c))
    if n == 0:
        raise ValueError("Candidate count array cannot be empty.")
    q25, med, q75 = [float(x) for x in np.quantile(c, [0.25, 0.50, 0.75], method="linear")]
    return {
        "n_users": n,
        "mean_candidates": float(c.mean()),
        "median_candidates": med,
        "std_candidates": float(c.std(ddof=1)) if n > 1 else 0.0,
        "min_candidates": int(c.min()),
        "q25_candidates": q25,
        "q75_candidates": q75,
        "max_candidates": int(c.max()),
        "n_zero_candidates": int((c == 0).sum()),
        "pct_zero_candidates": float((c == 0).mean() * 100.0),
        "n_lt_5_candidates": int((c < 5).sum()),
        "pct_lt_5_candidates": float((c < 5).mean() * 100.0),
        "n_lt_7_candidates": int((c < 7).sum()),
        "pct_lt_7_candidates": float((c < 7).mean() * 100.0),
    }


def compute_theoretical_precision_ceilings(
    relevant_mask: np.ndarray,
    eligible_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute exact individual & aggregate theoretical Precision@5 and Precision@7 ceilings.

    For each user u:
      n_rel_elig(u) = |R_u ∩ C_u|
      P@K_max(u) = min(K, n_rel_elig(u)) / K
    Aggregate P3 ceiling = mean_u(P@K_max(u)) over all N cohort users.
    Adopter-conditional ceiling = mean_u(P@K_max(u)) over users with n_rel_elig(u) > 0.
    """
    rel = np.asarray(relevant_mask, dtype=bool)
    elig = np.asarray(eligible_mask, dtype=bool)
    if rel.shape != elig.shape or rel.ndim != 2:
        raise ValueError(f"relevant_mask {rel.shape} and eligible_mask {elig.shape} must match and be 2D.")
    eff_rel = rel & elig
    n_rel_u = eff_rel.sum(axis=1).astype(np.int64)
    n_elig_u = elig.sum(axis=1).astype(np.int64)
    # Tight upper bound considering both |R_u ∩ C_u| and available candidates |C_u| (already |R_u ∩ C_u| <= |C_u|)
    p5_u = np.minimum(5, n_rel_u).astype(np.float64) / 5.0
    p7_u = np.minimum(7, n_rel_u).astype(np.float64) / 7.0

    has_rel = n_rel_u > 0
    n_total = int(len(n_rel_u))
    n_adopters = int(has_rel.sum())
    return {
        "n_users": n_total,
        "n_users_with_relevant_target": n_adopters,
        "pct_users_with_relevant_target": float(n_adopters / n_total * 100.0) if n_total else 0.0,
        "mean_relevant_targets_per_user": float(n_rel_u.mean()),
        "mean_relevant_targets_among_adopters": float(n_rel_u[has_rel].mean()) if n_adopters else 0.0,
        "max_relevant_targets_per_user": int(n_rel_u.max()) if n_total else 0,
        "n_users_with_gt_5_relevant_targets": int((n_rel_u > 5).sum()),
        "n_users_with_gt_7_relevant_targets": int((n_rel_u > 7).sum()),
        "p5_max_p3": float(p5_u.mean()),
        "p7_max_p3": float(p7_u.mean()),
        "p5_max_adopter_conditional": float(p5_u[has_rel].mean()) if n_adopters else 0.0,
        "p7_max_adopter_conditional": float(p7_u[has_rel].mean()) if n_adopters else 0.0,
        "p5_max_individual_std": float(p5_u.std(ddof=1)) if n_total > 1 else 0.0,
        "p7_max_individual_std": float(p7_u.std(ddof=1)) if n_total > 1 else 0.0,
        "p5_max_individual_max": float(p5_u.max()) if n_total else 0.0,
        "p7_max_individual_max": float(p7_u.max()) if n_total else 0.0,
        "mean_eligible_candidates": float(n_elig_u.mean()),
    }


def run_a05_candidate_and_ceiling_analysis(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    top7_df: pd.DataFrame | None = None,
    include_validation_origin: bool = True,
    ceiling_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute candidate distributions and theoretical P@5 / P@7 ceilings under both eligibility regimes."""
    if ctx.products_df is None:
        raise RuntimeError("A05 requires products_df for ownership_plus_age eligibility masks.")
    products_aligned = align_products_to_catalog(ctx.products_df, ctx.product_ids)

    origins = ([ctx.validation_origin] if include_validation_origin else []) + list(ctx.outer_origins)
    checkpoints = ctx.load_all_checkpoints()
    p5_col = RELEVANCE_AND_VARIETY_METRICS.index("precision@5")

    # Collect max observed Precision@5 per outer origin across all outer_eval checkpoints
    max_obs_p5_by_orig: dict[int, float] = {}
    for key, rec in checkpoints.items():
        if rec.get("step") != "outer_eval":
            continue
        res = rec.get("result", {})
        if res.get("status") != "TRAINED":
            continue
        orig = int(rec["hierarchy"]["origin"])
        p5_val = float(res["metrics"]["precision@5"])
        if "per_user_metrics_sha256" in res:
            arr = ctx.load_working_array(key, str(res["per_user_metrics_sha256"]))
            p5_val = max(p5_val, float(arr[:, p5_col].mean()))
        max_obs_p5_by_orig[orig] = max(max_obs_p5_by_orig.get(orig, -1.0), p5_val)

    max_obs_p7_by_orig: dict[int, float] = {}
    if top7_df is not None and not top7_df.empty:
        sub7 = top7_df.loc[top7_df["population_scope"] == "p3_all"]
        for orig_val, grp in sub7.groupby("origin_date"):
            max_obs_p7_by_orig[int(orig_val)] = float(grp["precision@7"].max())

    cand_rows: list[dict[str, Any]] = []
    ceiling_rows: list[dict[str, Any]] = []

    for orig in origins:
        bundle = ctx.get_bundle(orig)
        outcomes = ctx.get_outcomes(orig)
        coh = ctx.get_cohort(orig)
        exp_sha = ctx.get_expected_cohort_sha256(orig)
        if exp_sha is not None and coh.cohort_sha256 != exp_sha:
            raise AlignmentVerificationError(f"A05 cohort_sha256 mismatch at origin {orig}.")

        c_idx = coh.selected_user_indices
        elig_own = bundle.eligible_candidates[c_idx]
        prof_sub = bundle.profiles.iloc[c_idx].reset_index(drop=True)
        elig_age = elig_own & build_age_eligibility_mask(prof_sub, products_aligned)
        truth_own = outcomes.corrected_targets[c_idx]

        role = "validation_origin" if orig == ctx.validation_origin else "outer_cutoff"

        for regime, emask in (("ownership_only", elig_own), ("ownership_plus_age", elig_age)):
            dist_stats = compute_candidate_distribution_stats(emask.sum(axis=1))
            cand_rows.append(
                {
                    "cohort_scope": "P3_primary",
                    "origin_role": role,
                    "origin_date": int(orig),
                    "eligibility_regime": regime,
                    "catalog_size": len(ctx.product_ids),
                    **dist_stats,
                }
            )

            ceil_stats = compute_theoretical_precision_ceilings(truth_own, emask)
            obs_p5 = max_obs_p5_by_orig.get(orig) if (role == "outer_cutoff" and regime == "ownership_only") else None
            obs_p7 = max_obs_p7_by_orig.get(orig) if (role == "outer_cutoff" and regime == "ownership_only") else None

            if obs_p5 is not None and obs_p5 > ceil_stats["p5_max_p3"] + ceiling_tol:
                raise AssertionError(
                    f"Observed Precision@5 ({obs_p5:.6f}) exceeds theoretical ceiling ({ceil_stats['p5_max_p3']:.6f}) at origin {orig}!"
                )
            if obs_p7 is not None and obs_p7 > ceil_stats["p7_max_p3"] + ceiling_tol:
                raise AssertionError(
                    f"Observed Precision@7 ({obs_p7:.6f}) exceeds theoretical ceiling ({ceil_stats['p7_max_p3']:.6f}) at origin {orig}!"
                )

            ceiling_rows.append(
                {
                    "cohort_scope": "P3_primary",
                    "origin_role": role,
                    "origin_date": int(orig),
                    "eligibility_regime": regime,
                    "target_definition": "corrected_targets_intersect_regime_eligibility",
                    "max_observed_precision@5_outer": obs_p5,
                    "observed_p5_le_ceiling": (obs_p5 <= ceil_stats["p5_max_p3"] + ceiling_tol) if obs_p5 is not None else None,
                    "max_observed_precision@7_outer": obs_p7,
                    "observed_p7_le_ceiling": (obs_p7 <= ceil_stats["p7_max_p3"] + ceiling_tol) if obs_p7 is not None else None,
                    "p5_attainment_ratio_obs_over_ceiling": (
                        float(obs_p5 / ceil_stats["p5_max_p3"]) if (obs_p5 is not None and ceil_stats["p5_max_p3"] > 0) else None
                    ),
                    **ceil_stats,
                }
            )

    cand_df = pd.DataFrame(cand_rows)
    ceil_df = pd.DataFrame(ceiling_rows)

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_csv(out_dir / "CANDIDATE_DISTRIBUTIONS.csv", cand_df)
        atomic_write_csv(out_dir / "THEORETICAL_METRIC_CEILINGS.csv", ceil_df)

    return {
        "candidate_distributions_df": cand_df,
        "theoretical_ceilings_df": ceil_df,
    }
