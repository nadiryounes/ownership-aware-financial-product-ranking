"""LOT A — A06: Customer prior-acquisition history stratification (0, 1, >=2 strictly pre-cutoff) (Section 10)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.constants import STATE_OWNED
from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS

from .common import AlignmentVerificationError, PrimaryRunContext, atomic_write_csv

KEY_HIGHLIGHTED_FAMILIES: frozenset[str] = frozenset(
    {"implicit_als", "item_cf", "hprr", "sequential_gru", "gradient_boosting"}
)


def compute_prior_acquisition_counts(bundle: Any, user_indices: np.ndarray) -> np.ndarray:
    """Count total strictly pre-cutoff observed eligible acquisition events per customer.

    Distinct from products owned at cutoff (`(ownership_state == STATE_OWNED).sum(axis=1)`):
    a customer can own several products at first observation yet have 0 observed prior acquisitions.
    """
    bundle.assert_no_future_leakage()
    u_idx = np.asarray(user_indices, dtype=np.int64)
    total = np.zeros(len(u_idx), dtype=np.int64)
    for d_int, mat in sorted(bundle.monthly_acquisition_baskets.items()):
        if int(d_int) > int(bundle.origin_date):
            raise AssertionError("Post-cutoff basket detected during A06 history count.")
        if mat.nnz == 0:
            continue
        sub = mat[u_idx]
        total += np.asarray(sub.sum(axis=1)).ravel().astype(np.int64)
    return total


def assign_history_stratum(prior_acq_counts: np.ndarray) -> np.ndarray:
    c = np.asarray(prior_acq_counts, dtype=np.int64)
    out = np.full(len(c), "2_or_more_prior_acquisitions", dtype=object)
    out[c == 0] = "0_prior_acquisitions"
    out[c == 1] = "1_prior_acquisition"
    return out


def _bootstrap_ci_mean(values: np.ndarray, *, seed: int = 42, n_boot: int = 1000, min_n: int = 20) -> tuple[float | None, float | None]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < int(min_n):
        return None, None
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        means[b] = float(arr[idx].mean())
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return float(lo), float(hi)


def run_a06_history_stratification(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    ci_min_n: int = 20,
) -> pd.DataFrame:
    """Stratify outer performance by strictly pre-cutoff observed prior acquisitions (0, 1, >=2)."""
    checkpoints = ctx.load_all_checkpoints()
    idx_map = {m: RELEVANCE_AND_VARIETY_METRICS.index(m) for m in ("ndcg@5", "map@5", "precision@5", "recall@5", "hitrate@5")}

    # Index outer_eval matrices by (origin, family) -> list of (seed, pu_matrix)
    outer_mats: dict[tuple[int, str], list[tuple[int, np.ndarray]]] = {}
    for key, rec in sorted(checkpoints.items()):
        if rec.get("step") != "outer_eval":
            continue
        res = rec.get("result", {})
        if res.get("status") != "TRAINED" or "per_user_metrics_sha256" not in res:
            continue
        orig = int(rec["hierarchy"]["origin"])
        fam = str(rec["hierarchy"]["family"])
        seed = int(rec["hierarchy"]["seed"])
        if orig not in ctx.outer_origins:
            continue
        exp_sha = ctx.get_expected_cohort_sha256(orig)
        if exp_sha is not None and res.get("cohort_sha256") != exp_sha:
            raise AlignmentVerificationError(f"A06 cohort_sha256 mismatch on {key}.")
        arr = ctx.load_working_array(key, str(res["per_user_metrics_sha256"]))
        outer_mats.setdefault((orig, fam), []).append((seed, arr))

    strata_order = ("0_prior_acquisitions", "1_prior_acquisition", "2_or_more_prior_acquisitions")
    families = list(ctx.families) if ctx.families else sorted({fam for _, fam in outer_mats.keys()})
    rows: list[dict[str, Any]] = []

    for orig in ctx.outer_origins:
        bundle = ctx.get_bundle(orig)
        outcomes = ctx.get_outcomes(orig)
        coh = ctx.get_cohort(orig)
        exp_sha = ctx.get_expected_cohort_sha256(orig)
        if exp_sha is not None and coh.cohort_sha256 != exp_sha:
            raise AlignmentVerificationError(f"A06 cohort_sha256 mismatch at origin {orig}.")

        c_idx = coh.selected_user_indices
        prior_acq = compute_prior_acquisition_counts(bundle, c_idx)
        strata = assign_history_stratum(prior_acq)
        owned_count = (bundle.ownership_state[c_idx] == STATE_OWNED).sum(axis=1)
        has_future_acq = outcomes.corrected_targets[c_idx].any(axis=1)

        for fam in families:
            seed_list = sorted(outer_mats.get((orig, fam), []), key=lambda x: x[0])
            if not seed_list:
                continue
            # Average per-user metric matrices across seeds BEFORE stratification & bootstrap (no seed pseudoreplication!)
            pu_avg = np.mean(np.stack([m for _, m in seed_list], axis=0), axis=0)
            if pu_avg.shape[0] != len(c_idx):
                raise AlignmentVerificationError(f"A06 row count mismatch for {orig}/{fam}.")

            for stratum in strata_order:
                smask = strata == stratum
                for pop_scope, mask in (
                    ("p3_all", smask),
                    ("adopter_conditional", smask & has_future_acq),
                ):
                    n_sub = int(mask.sum())
                    base = {
                        "analysis_role": "secondary_stratified_pre_cutoff_acquisitions",
                        "origin_date": int(orig),
                        "family": fam,
                        "is_highlighted_family": fam in KEY_HIGHLIGHTED_FAMILIES,
                        "history_stratum": stratum,
                        "population_scope": pop_scope,
                        "n_seeds_averaged": len(seed_list),
                        "n_users": n_sub,
                        "stratum_total_users_p3": int(smask.sum()),
                        "future_adoption_rate": float(has_future_acq[smask].mean()) if int(smask.sum()) > 0 else None,
                        "mean_owned_products_at_cutoff": float(owned_count[mask].mean()) if n_sub > 0 else None,
                        "pct_zero_owned_at_cutoff": float((owned_count[mask] == 0).mean() * 100.0) if n_sub > 0 else None,
                        "prior_acq_ne_owned_note": "Prior acquisitions count strictly pre-cutoff 0->1 transitions; users with 0 prior acquisitions may still own >=1 product at cutoff.",
                    }
                    if n_sub == 0:
                        for m_name in ("ndcg@5", "map@5", "precision@5", "recall@5", "hitrate@5"):
                            base[m_name] = None
                        base["ndcg@5_ci_low"] = None
                        base["ndcg@5_ci_high"] = None
                        base["map@5_ci_low"] = None
                        base["map@5_ci_high"] = None
                    else:
                        for m_name, c_i in idx_map.items():
                            base[m_name] = float(pu_avg[mask, c_i].mean())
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
                        base["ndcg@5_ci_low"] = n_lo
                        base["ndcg@5_ci_high"] = n_hi
                        base["map@5_ci_low"] = m_lo
                        base["map@5_ci_high"] = m_hi
                    rows.append(base)

    df = pd.DataFrame(rows)
    if output_dir is not None:
        atomic_write_csv(Path(output_dir) / "HISTORY_STRATIFIED_RESULTS.csv", df)
    return df
