"""LOT A — A07: Monthly eligible acquisition distributions and popularity temporal drift analysis (Section 11)."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.temporal_panel import (
    STRICT_PRIMARY_POLICY,
    _accepted_acquisition_types,
    classify_panel_transitions,
)

from .common import PrimaryRunContext, atomic_write_csv, json_safe


def _safe_rank_corr(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return None, None
    rho, _ = spearmanr(a, b)
    tau, _ = kendalltau(a, b)
    return (
        float(rho) if np.isfinite(rho) else None,
        float(tau) if np.isfinite(tau) else None,
    )


def _topk_products(counts: np.ndarray, product_ids: tuple[str, ...], k: int) -> list[str]:
    order = np.lexsort((np.arange(len(counts)), -counts))
    return [product_ids[int(i)] for i in order[: min(k, len(order))] if counts[int(i)] > 0]


def _jaccard(a: list[str], b: list[str]) -> float | None:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return None
    return float(len(sa & sb) / len(sa | sb))


def _concentration_metrics(counts: np.ndarray) -> dict[str, float]:
    total = float(counts.sum())
    if total <= 0.0:
        return {"hhi": 0.0, "entropy_bits": 0.0, "top1_share": 0.0, "top3_share": 0.0, "top5_share": 0.0}
    shares = counts / total
    s_sorted = np.sort(shares)[::-1]
    nz = shares[shares > 0.0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return {
        "hhi": float(np.sum(shares * shares)),
        "entropy_bits": entropy,
        "top1_share": float(s_sorted[:1].sum()),
        "top3_share": float(s_sorted[:3].sum()),
        "top5_share": float(s_sorted[:5].sum()),
    }


def run_a07_popularity_drift(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    oct_cutoff: int = 20151028,
    jan_cutoff: int = 20160128,
    test_start: int = 20160228,
    test_end: int = 20160528,
) -> dict[str, Any]:
    """Analyze monthly eligible acquisition volumes, concentration, rank stability, and Oct-2015 vs Jan-2016 drift."""
    if ctx.panel_df is None:
        raise RuntimeError("A07 requires panel_df to reconstruct monthly eligible acquisition distributions.")

    trans_df, trans_summary = classify_panel_transitions(ctx.panel_df, ctx.product_ids)
    accepted = _accepted_acquisition_types(STRICT_PRIMARY_POLICY)
    acq_df = trans_df.loc[trans_df["transition_type"].isin(accepted)].copy()

    all_panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    # Transition months exclude the very first panel month (no predecessor month exists for 0->1 transition)
    transition_months = all_panel_dates[1:] if len(all_panel_dates) > 1 else []
    n_items = len(ctx.product_ids)
    pid_to_idx = {pid: j for j, pid in enumerate(ctx.product_ids)}

    monthly_counts: dict[int, np.ndarray] = {m: np.zeros(n_items, dtype=np.int64) for m in transition_months}
    if not acq_df.empty:
        grouped = acq_df.groupby(["date_int", "product_id"]).size()
        for (d_val, pid), cnt in grouped.items():
            d_int = int(d_val)
            if d_int in monthly_counts and str(pid) in pid_to_idx:
                monthly_counts[d_int][pid_to_idx[str(pid)]] = int(cnt)

    # Build MONTHLY_ADOPTION_DISTRIBUTIONS.csv
    dist_rows: list[dict[str, Any]] = []
    month_summaries: list[dict[str, Any]] = []
    prev_counts: np.ndarray | None = None
    prev_total: int | None = None

    for m in transition_months:
        cnts = monthly_counts[m]
        tot = int(cnts.sum())
        conc = _concentration_metrics(cnts)
        order = np.lexsort((np.arange(n_items), -cnts))
        ranks = np.empty(n_items, dtype=np.int64)
        ranks[order] = np.arange(1, n_items + 1)

        month_summaries.append(
            {
                "month_date": int(m),
                "total_eligible_acquisitions": tot,
                "mom_volume_rel_change": (float((tot - prev_total) / prev_total) if (prev_total and prev_total > 0) else None),
                "dominant_product": ctx.product_ids[int(order[0])] if tot > 0 else None,
                "top5_products": _topk_products(cnts, ctx.product_ids, 5),
                "top7_products": _topk_products(cnts, ctx.product_ids, 7),
                **conc,
            }
        )

        for j, pid in enumerate(ctx.product_ids):
            c_val = int(cnts[j])
            share = float(c_val / tot) if tot > 0 else 0.0
            prev_c = int(prev_counts[j]) if prev_counts is not None else None
            rel_var = (float((c_val - prev_c) / prev_c) if (prev_c is not None and prev_c > 0) else None)
            dist_rows.append(
                {
                    "month_date": int(m),
                    "product_idx": int(j),
                    "product_id": pid,
                    "eligible_acquisitions": c_val,
                    "month_total_acquisitions": tot,
                    "share": share,
                    "rank_in_month": int(ranks[j]),
                    "mom_relative_change": rel_var,
                    "month_hhi": conc["hhi"],
                    "month_top1_share": conc["top1_share"],
                    "month_top3_share": conc["top3_share"],
                    "month_top5_share": conc["top5_share"],
                }
            )
        prev_counts = cnts
        prev_total = tot

    # Consecutive-month stability
    consecutive_stability: list[dict[str, Any]] = []
    for i in range(1, len(transition_months)):
        m0, m1 = transition_months[i - 1], transition_months[i]
        c0, c1 = monthly_counts[m0], monthly_counts[m1]
        rho, tau = _safe_rank_corr(c0, c1)
        t5_0, t5_1 = _topk_products(c0, ctx.product_ids, 5), _topk_products(c1, ctx.product_ids, 5)
        t7_0, t7_1 = _topk_products(c0, ctx.product_ids, 7), _topk_products(c1, ctx.product_ids, 7)
        consecutive_stability.append(
            {
                "month_from": int(m0),
                "month_to": int(m1),
                "spearman_rho": rho,
                "kendall_tau": tau,
                "top5_overlap_count": len(set(t5_0) & set(t5_1)),
                "top5_jaccard": _jaccard(t5_0, t5_1),
                "top7_overlap_count": len(set(t7_0) & set(t7_1)),
                "top7_jaccard": _jaccard(t7_0, t7_1),
            }
        )

    # Compare cumulative popularity histories: Oct 2015 (<=20151028) vs Jan 2016 (<=20160128) vs Feb-May 2016 target window
    def _sum_range(lo: int | None, hi: int | None) -> np.ndarray:
        acc = np.zeros(n_items, dtype=np.int64)
        for m, vec in monthly_counts.items():
            if (lo is None or m >= lo) and (hi is None or m <= hi):
                acc += vec
        return acc

    oct_hist = _sum_range(None, oct_cutoff)
    jan_hist = _sum_range(None, jan_cutoff)
    nov_jan_delta = _sum_range(oct_cutoff + 1, jan_cutoff)
    feb_may_target = _sum_range(test_start, test_end)

    rho_oct_jan, tau_oct_jan = _safe_rank_corr(oct_hist, jan_hist)
    rho_oct_tgt, tau_oct_tgt = _safe_rank_corr(oct_hist, feb_may_target)
    rho_jan_tgt, tau_jan_tgt = _safe_rank_corr(jan_hist, feb_may_target)
    rho_delta_tgt, tau_delta_tgt = _safe_rank_corr(nov_jan_delta, feb_may_target)

    oct_top5 = _topk_products(oct_hist, ctx.product_ids, 5)
    jan_top5 = _topk_products(jan_hist, ctx.product_ids, 5)
    tgt_top5 = _topk_products(feb_may_target, ctx.product_ids, 5)
    oct_top7 = _topk_products(oct_hist, ctx.product_ids, 7)
    jan_top7 = _topk_products(jan_hist, ctx.product_ids, 7)
    tgt_top7 = _topk_products(feb_may_target, ctx.product_ids, 7)

    # Product-level rank & share shifts between Oct 2015 cumulative and Jan 2016 cumulative vs Feb-May 2016
    def _ranks(vec: np.ndarray) -> np.ndarray:
        ord_i = np.lexsort((np.arange(n_items), -vec))
        r = np.empty(n_items, dtype=np.int64)
        r[ord_i] = np.arange(1, n_items + 1)
        return r

    r_oct, r_jan, r_tgt = _ranks(oct_hist), _ranks(jan_hist), _ranks(feb_may_target)
    s_oct = oct_hist / max(1.0, float(oct_hist.sum()))
    s_jan = jan_hist / max(1.0, float(jan_hist.sum()))
    s_tgt = feb_may_target / max(1.0, float(feb_may_target.sum()))
    product_shifts = []
    for j, pid in enumerate(ctx.product_ids):
        product_shifts.append(
            {
                "product_id": pid,
                "oct_hist_count": int(oct_hist[j]),
                "jan_hist_count": int(jan_hist[j]),
                "nov_jan_added_count": int(nov_jan_delta[j]),
                "feb_may_target_count": int(feb_may_target[j]),
                "oct_hist_share": float(s_oct[j]),
                "jan_hist_share": float(s_jan[j]),
                "feb_may_target_share": float(s_tgt[j]),
                "share_shift_jan_minus_oct": float(s_jan[j] - s_oct[j]),
                "rank_oct_hist": int(r_oct[j]),
                "rank_jan_hist": int(r_jan[j]),
                "rank_feb_may_target": int(r_tgt[j]),
                "rank_shift_jan_minus_oct": int(r_jan[j] - r_oct[j]),
            }
        )

    dist_df = pd.DataFrame(dist_rows)
    analysis = json_safe(
        {
            "status": "PASS",
            "task": "A07_POPULARITY_TEMPORAL_DRIFT_ANALYSIS",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "panel_months_total": len(all_panel_dates),
            "transition_months_analyzed": [int(m) for m in transition_months],
            "transition_summary": {
                "certain_acquisitions": int(trans_summary.certain_acquisitions),
                "certain_reacquisitions": int(trans_summary.certain_reacquisitions),
                "certain_closures": int(trans_summary.certain_closures),
                "gap_acquisitions_excluded": int(trans_summary.gap_acquisitions),
            },
            "monthly_summaries": month_summaries,
            "consecutive_month_rank_stability": consecutive_stability,
            "oct2015_vs_jan2016_popularity_comparison": {
                "oct_cutoff_date": int(oct_cutoff),
                "jan_cutoff_date": int(jan_cutoff),
                "target_window": [int(test_start), int(test_end)],
                "oct_hist_total": int(oct_hist.sum()),
                "jan_hist_total": int(jan_hist.sum()),
                "nov_jan_incremental_total": int(nov_jan_delta.sum()),
                "feb_may_target_total": int(feb_may_target.sum()),
                "oct_vs_jan_spearman": rho_oct_jan,
                "oct_vs_jan_kendall": tau_oct_jan,
                "oct_vs_feb_may_target_spearman": rho_oct_tgt,
                "oct_vs_feb_may_target_kendall": tau_oct_tgt,
                "jan_vs_feb_may_target_spearman": rho_jan_tgt,
                "jan_vs_feb_may_target_kendall": tau_jan_tgt,
                "nov_jan_incremental_vs_feb_may_spearman": rho_delta_tgt,
                "nov_jan_incremental_vs_feb_may_kendall": tau_delta_tgt,
                "oct_top5": oct_top5,
                "jan_top5": jan_top5,
                "feb_may_target_top5": tgt_top5,
                "oct_vs_jan_top5_jaccard": _jaccard(oct_top5, jan_top5),
                "oct_vs_target_top5_jaccard": _jaccard(oct_top5, tgt_top5),
                "jan_vs_target_top5_jaccard": _jaccard(jan_top5, tgt_top5),
                "oct_vs_target_top7_jaccard": _jaccard(oct_top7, tgt_top7),
                "jan_vs_target_top7_jaccard": _jaccard(jan_top7, tgt_top7),
                "historical_mission02_ndcg5_context": {
                    "global_popularity_oct2015_protocol_A": 0.552003621,
                    "updated_global_popularity_jan2016_protocol_A": 0.544202714,
                    "historical_ndcg_drop": -0.007800907,
                    "interpretation": (
                        "Adding Nov 2015 - Jan 2016 acquisitions shifts cumulative popularity ranks/shares; "
                        "if Nov-Jan acquisition mix differs from Feb-May 2016, updating global popularity "
                        "can reduce NDCG@5 on the Feb-May window due to short-term distribution shift."
                    ),
                },
                "product_level_shifts": product_shifts,
            },
            "methodological_disclaimer_drift_vs_seasonality": (
                "The Santander panel covers only 17 consecutive months (January 2015 to May 2016, i.e., "
                "16 transition months). Because less than two complete annual cycles are observed, "
                "month-to-month shifts document observed temporal drift / non-stationarity and CANNOT "
                "demonstrate recurring multi-year seasonality."
            ),
        }
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_csv(out_dir / "MONTHLY_ADOPTION_DISTRIBUTIONS.csv", dist_df)
        atomic_write_json(out_dir / "POPULARITY_DRIFT_ANALYSIS.json", analysis)

    return {
        "monthly_distributions_df": dist_df,
        "drift_analysis": analysis,
    }
