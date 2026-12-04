"""Mission 08-A — Task C: Strictly read-only, aggregate-only snapshot recency audit on the original 10,000-user historical cohort."""
from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.constants import CANONICAL_PRODUCT_IDS
from digital_4739767_m4.orchestrator import atomic_write_json, sha256_file

from .common import (
    assert_disjoint_path,
    atomic_write_csv,
    json_safe,
)

HISTORICAL_TRAIN_PROFILE_CUTOFF = 20151028
HISTORICAL_DECISION_CUTOFF = 20160128

HISTORICAL_RECENCY_COLUMNS: list[str] = [
    "table_section",
    "subpopulation",
    "category_key",
    "recency_months_at_decision",
    "user_count",
    "denominator_group",
    "denominator_count",
    "share",
    "train_profile_cutoff_date",
    "decision_cutoff_date",
    "artificial_state_reconstruction",
    "substitute_cohort_used",
    "execution_status",
]


def _month_diff_yyyymmdd(later: int, earlier: int) -> int:
    return ((later // 10000) - (earlier // 10000)) * 12 + (((later // 100) % 100) - ((earlier // 100) % 100))


def _normalize_id_series(ser: pd.Series) -> np.ndarray:
    """Normalize space-padded integer customer IDs identically to Mission 03 audit_local.py."""
    return pd.to_numeric(ser, errors="raise").astype(np.int64).astype(str).to_numpy()


def _write_not_recoverable(
    reason: str,
    output_dir: Path | None,
    *,
    checked_paths: dict[str, str | None],
) -> dict[str, Any]:
    rows = [
        {
            "table_section": "recovery_status",
            "subpopulation": "historical_canonical_10000",
            "category_key": reason,
            "recency_months_at_decision": None,
            "user_count": 0,
            "denominator_group": "historical_canonical_10000",
            "denominator_count": 0,
            "share": None,
            "train_profile_cutoff_date": HISTORICAL_TRAIN_PROFILE_CUTOFF,
            "decision_cutoff_date": HISTORICAL_DECISION_CUTOFF,
            "artificial_state_reconstruction": False,
            "substitute_cohort_used": False,
            "execution_status": "NOT_RECOVERABLE",
        }
    ]
    df = pd.DataFrame(rows)[HISTORICAL_RECENCY_COLUMNS]
    summary = json_safe(
        {
            "status": "NOT_RECOVERABLE",
            "mission": "08-A",
            "task": "TaskC_HISTORICAL_PROFILE_RECENCY",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "not_recoverable_reason": reason,
            "substitute_cohort_used": False,
            "artificial_state_reconstruction": False,
            "checked_paths": checked_paths,
        }
    )
    if output_dir is not None:
        out_p = Path(output_dir)
        atomic_write_csv(out_p / "HISTORICAL_PROFILE_RECENCY.csv", df)
        atomic_write_json(out_p / "HISTORICAL_PROFILE_RECENCY_SUMMARY.json", summary)
    return {"recency_df": df, "summary": summary}


def run_task_c_historical_profile_recency(
    per_user_metrics_path: Path | None,
    profiles_path: Path | None,
    raw_panel_path: Path | None,
    output_dir: Path | None = None,
    *,
    protected_paths: list[Path | None] | None = None,
    train_cutoff: int = HISTORICAL_TRAIN_PROFILE_CUTOFF,
    decision_cutoff: int = HISTORICAL_DECISION_CUTOFF,
    expected_counts: dict[str, int] | None = None,
    chunksize: int = 250_000,
) -> dict[str, Any]:
    """Audit historical 10,000-user cohort (1,509 / 801 / 708) and compute aggregate recency distributions ONLY.

    If exact historical cohort inputs are unavailable or fail cohort identity checks, returns explicit
    `NOT_RECOVERABLE` and NEVER substitutes another cohort (such as a P3 cohort).
    """
    if output_dir is not None:
        assert_disjoint_path(Path(output_dir), list(protected_paths or []), label="task_c_output_dir")

    checked_paths = {
        "per_user_metrics_path": str(per_user_metrics_path) if per_user_metrics_path is not None else None,
        "profiles_path": str(profiles_path) if profiles_path is not None else None,
        "raw_panel_path": str(raw_panel_path) if raw_panel_path is not None else None,
    }

    exp = expected_counts if expected_counts is not None else {
        "canonical_cohort": 10000,
        "profile_absent_oct": 1509,
        "observed_after_oct_by_jan_cutoff": 801,
        "observed_only_after_jan_cutoff": 708,
    }

    for label, p in (
        ("historical_per_user_metrics_nba_csv", per_user_metrics_path),
        ("historical_prepared_profiles_csv", profiles_path),
        ("raw_santander_train_ver2_csv", raw_panel_path),
    ):
        if p is None or not Path(p).is_file():
            return _write_not_recoverable(
                f"exact_historical_source_missing:{label}",
                output_dir,
                checked_paths=checked_paths,
            )

    p_metrics = Path(per_user_metrics_path).resolve()
    p_profiles = Path(profiles_path).resolve()
    p_raw = Path(raw_panel_path).resolve()

    # 1. Recover exact historical canonical cohort from per_user_metrics_nba.csv (model == 'hprr')
    try:
        per_df = pd.read_csv(p_metrics, usecols=["model", "customer_id"], dtype=str, keep_default_na=False)
    except Exception as exc:
        return _write_not_recoverable(
            f"unreadable_historical_cohort_file:{type(exc).__name__}",
            output_dir,
            checked_paths=checked_paths,
        )

    ref_df = per_df.loc[per_df["model"] == "hprr"]
    if ref_df.empty:
        return _write_not_recoverable(
            "historical_cohort_missing_hprr_rows",
            output_dir,
            checked_paths=checked_paths,
        )

    cohort_ids = _normalize_id_series(ref_df["customer_id"])
    n_coh = len(cohort_ids)
    if len(set(cohort_ids.tolist())) != n_coh:
        return _write_not_recoverable(
            "historical_cohort_contains_duplicate_customers",
            output_dir,
            checked_paths=checked_paths,
        )
    if "canonical_cohort" in exp and n_coh != int(exp["canonical_cohort"]):
        return _write_not_recoverable(
            f"historical_cohort_size_mismatch:observed={n_coh}_expected={exp['canonical_cohort']}",
            output_dir,
            checked_paths=checked_paths,
        )

    cindex = pd.Index(cohort_ids)

    # 2. Identify prepared October 2015 profile presence (strictly read-only in memory)
    prof_df = pd.read_csv(p_profiles, usecols=["customer_id"], dtype=str, keep_default_na=False)
    prof_id_set = set(_normalize_id_series(prof_df["customer_id"]).tolist())
    present_oct = np.array([cid in prof_id_set for cid in cohort_ids], dtype=bool)
    absent_oct = ~present_oct

    # 3. Stream raw panel strictly in memory to compute first/last snapshot dates & aggregate completeness
    raw_header = pd.read_csv(p_raw, nrows=0).columns.tolist()
    if "ncodpers" not in raw_header or "fecha_dato" not in raw_header:
        return _write_not_recoverable(
            "raw_panel_missing_ncodpers_or_fecha_dato",
            output_dir,
            checked_paths=checked_paths,
        )
    product_cols = [f"ind_{pid}_ult1" for pid in CANONICAL_PRODUCT_IDS if f"ind_{pid}_ult1" in raw_header]
    opt_demo_cols = [c for c in ("age", "antiguedad", "renta", "segmento") if c in raw_header]
    usecols = ["ncodpers", "fecha_dato", *opt_demo_cols, *product_cols]

    first_date = np.zeros(n_coh, dtype=np.int32)
    last_date_le_cutoff = np.zeros(n_coh, dtype=np.int32)
    first_date_le_cutoff = np.zeros(n_coh, dtype=np.int32)
    months_oct_to_jan = np.zeros(n_coh, dtype=np.int16)
    seen_cohort_user_dates: set[tuple[int, int]] = set()
    dup_user_dates = 0

    # Aggregate completeness indicators at last available snapshot <= decision_cutoff (no reconstruction!)
    last_age_ok = np.zeros(n_coh, dtype=bool)
    last_sen_ok = np.zeros(n_coh, dtype=bool)
    last_inc_ok = np.zeros(n_coh, dtype=bool)
    last_seg_ok = np.zeros(n_coh, dtype=bool)
    last_prod24_ok = np.zeros(n_coh, dtype=bool)

    raw_rows_scanned = 0
    cohort_rows_matched = 0

    for chunk in pd.read_csv(p_raw, usecols=usecols, dtype=str, chunksize=int(chunksize)):
        raw_rows_scanned += len(chunk)
        ids_norm = _normalize_id_series(chunk["ncodpers"])
        ix = cindex.get_indexer(ids_norm)
        hit = ix >= 0
        if not hit.any():
            continue

        sub = chunk.loc[hit].reset_index(drop=True)
        u_hit = ix[hit]
        d_hit = sub["fecha_dato"].str.replace("-", "", regex=False).astype(np.int32).to_numpy()
        cohort_rows_matched += len(u_hit)

        # Pre-parse optional completeness flags for matched rows only (tiny subset!)
        age_ok = (
            pd.to_numeric(sub["age"], errors="coerce").notna().to_numpy()
            if "age" in sub.columns
            else np.zeros(len(sub), dtype=bool)
        )
        if "antiguedad" in sub.columns:
            sen_num = pd.to_numeric(sub["antiguedad"], errors="coerce").to_numpy()
            sen_ok = np.isfinite(sen_num) & (sen_num >= 0)
        else:
            sen_ok = np.zeros(len(sub), dtype=bool)
        inc_ok = (
            pd.to_numeric(sub["renta"], errors="coerce").notna().to_numpy()
            if "renta" in sub.columns
            else np.zeros(len(sub), dtype=bool)
        )
        if "segmento" in sub.columns:
            seg_str = sub["segmento"].fillna("").astype(str).str.strip().to_numpy()
            seg_ok = (seg_str != "") & (seg_str.astype(str) != "NA") & (seg_str.astype(str) != "nan")
        else:
            seg_ok = np.zeros(len(sub), dtype=bool)
        if product_cols:
            p_vals = sub[product_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
            prod_ok = ~np.isnan(p_vals).any(axis=1)
        else:
            prod_ok = np.zeros(len(sub), dtype=bool)

        for k in range(len(u_hit)):
            u = int(u_hit[k])
            d = int(d_hit[k])
            key_ud = (u, d)
            if key_ud in seen_cohort_user_dates:
                dup_user_dates += 1
                continue
            seen_cohort_user_dates.add(key_ud)

            if first_date[u] == 0 or d < first_date[u]:
                first_date[u] = d
            if d <= int(decision_cutoff):
                if first_date_le_cutoff[u] == 0 or d < first_date_le_cutoff[u]:
                    first_date_le_cutoff[u] = d
                if d > int(train_cutoff):
                    months_oct_to_jan[u] += 1
                if d >= last_date_le_cutoff[u]:
                    last_date_le_cutoff[u] = d
                    last_age_ok[u] = bool(age_ok[k])
                    last_sen_ok[u] = bool(sen_ok[k])
                    last_inc_ok[u] = bool(inc_ok[k])
                    last_seg_ok[u] = bool(seg_ok[k])
                    last_prod24_ok[u] = bool(prod_ok[k])

    if dup_user_dates > 0:
        return _write_not_recoverable(
            f"ambiguous_duplicate_customer_month_rows:{dup_user_dates}",
            output_dir,
            checked_paths=checked_paths,
        )

    # 4. Partition exact counts and verify consistency with Mission 03 definitions
    n_present_oct = int(present_oct.sum())
    n_absent_oct = int(absent_oct.sum())

    mask_obs_oct_to_jan = absent_oct & (first_date > int(train_cutoff)) & (first_date <= int(decision_cutoff))
    mask_only_after_cutoff = absent_oct & (first_date > int(decision_cutoff))
    mask_never_observed = absent_oct & (first_date == 0)
    mask_inconsistent_absent_le_oct = absent_oct & (first_date > 0) & (first_date <= int(train_cutoff))
    mask_inconsistent_present_gt_oct = present_oct & ((first_date == 0) | (first_date > int(train_cutoff)))

    n_801 = int(mask_obs_oct_to_jan.sum())
    n_708 = int(mask_only_after_cutoff.sum())
    n_never = int(mask_never_observed.sum())
    n_incon_a = int(mask_inconsistent_absent_le_oct.sum())
    n_incon_p = int(mask_inconsistent_present_gt_oct.sum())

    # Partition integrity check: 801 + 708 + never + incon_a == 1509
    assert n_801 + n_708 + n_never + n_incon_a == n_absent_oct

    # Build strictly aggregate output table (zero individual records or customer IDs!)
    out_rows: list[dict[str, Any]] = []

    def _add(
        section: str,
        subpop: str,
        cat_key: str,
        rec_m: int | None,
        cnt: int,
        denom_grp: str,
        denom_cnt: int,
    ) -> None:
        out_rows.append(
            {
                "table_section": section,
                "subpopulation": subpop,
                "category_key": str(cat_key),
                "recency_months_at_decision": rec_m,
                "user_count": int(cnt),
                "denominator_group": denom_grp,
                "denominator_count": int(denom_cnt),
                "share": float(cnt / denom_cnt) if denom_cnt > 0 else 0.0,
                "train_profile_cutoff_date": int(train_cutoff),
                "decision_cutoff_date": int(decision_cutoff),
                "artificial_state_reconstruction": False,
                "substitute_cohort_used": False,
                "execution_status": "COMPLETED",
            }
        )

    # Section 1: Cohort partition verification (10,000 -> 8,491 / 1,509 -> 801 / 708 / 0)
    _add("cohort_partition", "canonical_historical_cohort", "total_canonical_cohort", None, n_coh, "canonical_historical_cohort", n_coh)
    _add("cohort_partition", "canonical_historical_cohort", "profile_present_at_oct_train_cutoff", None, n_present_oct, "canonical_historical_cohort", n_coh)
    _add("cohort_partition", "canonical_historical_cohort", "profile_absent_at_oct_train_cutoff", None, n_absent_oct, "canonical_historical_cohort", n_coh)
    _add("cohort_partition", "profile_absent_oct", "observed_after_oct_by_jan_cutoff", None, n_801, "profile_absent_oct", n_absent_oct)
    _add("cohort_partition", "profile_absent_oct", "observed_only_after_jan_cutoff", None, n_708, "profile_absent_oct", n_absent_oct)
    _add("cohort_partition", "profile_absent_oct", "never_observed_in_raw_panel", None, n_never, "profile_absent_oct", n_absent_oct)
    _add("cohort_partition", "consistency_check", "absent_in_prepared_profiles_but_seen_le_oct", None, n_incon_a, "profile_absent_oct", n_absent_oct)
    _add("cohort_partition", "consistency_check", "present_in_prepared_profiles_but_unseen_le_oct", None, n_incon_p, "profile_present_oct", n_present_oct)

    # Section 2: For the 801 clients — aggregate distribution of last available snapshot & recency at decision date
    idx_801 = np.flatnonzero(mask_obs_oct_to_jan)
    last_dates_801 = last_date_le_cutoff[idx_801]
    first_dates_801 = first_date_le_cutoff[idx_801]
    n_months_801 = months_oct_to_jan[idx_801]
    recency_801 = np.array([_month_diff_yyyymmdd(int(decision_cutoff), int(d)) for d in last_dates_801], dtype=np.int32)

    last_counter = collections.Counter(int(d) for d in last_dates_801.tolist())
    for d_val in sorted(last_counter.keys(), reverse=True):
        cnt = int(last_counter[d_val])
        rm = _month_diff_yyyymmdd(int(decision_cutoff), int(d_val))
        _add(
            "last_snapshot_recency_distribution",
            "observed_after_oct_by_jan_cutoff",
            f"last_snapshot_{d_val}",
            rm,
            cnt,
            "observed_after_oct_by_jan_cutoff",
            n_801,
        )

    n_exact_cutoff_801 = int((last_dates_801 == int(decision_cutoff)).sum())
    n_stale_cutoff_801 = n_801 - n_exact_cutoff_801
    _add("cutoff_snapshot_freshness", "observed_after_oct_by_jan_cutoff", "exact_decision_date_snapshot_0m", 0, n_exact_cutoff_801, "observed_after_oct_by_jan_cutoff", n_801)
    _add("cutoff_snapshot_freshness", "observed_after_oct_by_jan_cutoff", "stale_pre_decision_snapshot_gt_0m", None, n_stale_cutoff_801, "observed_after_oct_by_jan_cutoff", n_801)

    # Section 3: First observation date distribution among the 801 clients
    first_counter = collections.Counter(int(d) for d in first_dates_801.tolist())
    for d_val in sorted(first_counter.keys()):
        rm = _month_diff_yyyymmdd(int(decision_cutoff), int(d_val))
        _add(
            "first_snapshot_distribution",
            "observed_after_oct_by_jan_cutoff",
            f"first_snapshot_{d_val}",
            rm,
            int(first_counter[d_val]),
            "observed_after_oct_by_jan_cutoff",
            n_801,
        )

    # Section 4: Count of observed months in (oct, jan] among the 801 clients
    mc_counter = collections.Counter(int(m) for m in n_months_801.tolist())
    for m_val in sorted(mc_counter.keys()):
        _add(
            "observed_months_oct_to_jan_distribution",
            "observed_after_oct_by_jan_cutoff",
            f"observed_months_{m_val}",
            None,
            int(mc_counter[m_val]),
            "observed_after_oct_by_jan_cutoff",
            n_801,
        )

    # Section 5: Joint (first_date, last_date, n_months) aggregate distribution among the 801 clients
    joint_counter = collections.Counter(
        zip(first_dates_801.tolist(), last_dates_801.tolist(), n_months_801.tolist())
    )
    for (fd, ld, nm), cnt in sorted(joint_counter.items()):
        rm = _month_diff_yyyymmdd(int(decision_cutoff), int(ld))
        _add(
            "joint_first_last_snapshot_distribution",
            "observed_after_oct_by_jan_cutoff",
            f"first_{fd}__last_{ld}__months_{nm}",
            rm,
            int(cnt),
            "observed_after_oct_by_jan_cutoff",
            n_801,
        )

    # Section 6: Aggregate completeness at last available snapshot <= decision_cutoff (no artificial reconstruction)
    for field_name, arr_ok in (
        ("age_observed_at_last_snapshot", last_age_ok),
        ("seniority_nonnegative_at_last_snapshot", last_sen_ok),
        ("income_observed_at_last_snapshot", last_inc_ok),
        ("segment_observed_at_last_snapshot", last_seg_ok),
        ("all_24_products_known_at_last_snapshot", last_prod24_ok),
    ):
        _add(
            "last_snapshot_completeness_no_imputation",
            "observed_after_oct_by_jan_cutoff",
            field_name,
            None,
            int(arr_ok[idx_801].sum()),
            "observed_after_oct_by_jan_cutoff",
            n_801,
        )

    # Section 7: Post-cutoff first observation distribution for the 708 clients (confirming zero pre-cutoff snapshot)
    idx_708 = np.flatnonzero(mask_only_after_cutoff)
    post_first_counter = collections.Counter(int(d) for d in first_date[idx_708].tolist())
    for d_val in sorted(post_first_counter.keys()):
        _add(
            "post_cutoff_first_observation_distribution",
            "observed_only_after_jan_cutoff",
            f"first_seen_post_cutoff_{d_val}",
            None,
            int(post_first_counter[d_val]),
            "observed_only_after_jan_cutoff",
            n_708,
        )

    recency_df = pd.DataFrame(out_rows)[HISTORICAL_RECENCY_COLUMNS]

    count_checks = {
        "canonical_cohort_matches_expected": n_coh == int(exp["canonical_cohort"]) if "canonical_cohort" in exp else True,
        "profile_absent_oct_matches_expected": n_absent_oct == int(exp["profile_absent_oct"]) if "profile_absent_oct" in exp else True,
        "observed_oct_to_jan_matches_expected": n_801 == int(exp["observed_after_oct_by_jan_cutoff"]) if "observed_after_oct_by_jan_cutoff" in exp else True,
        "observed_only_after_cutoff_matches_expected": n_708 == int(exp["observed_only_after_jan_cutoff"]) if "observed_only_after_jan_cutoff" in exp else True,
        "zero_never_observed": n_never == 0,
        "zero_prepared_vs_raw_oct_inconsistency": (n_incon_a == 0 and n_incon_p == 0),
    }

    recency_stats_801 = (
        {
            "n_users": n_801,
            "mean_recency_months": float(recency_801.mean()),
            "median_recency_months": float(np.median(recency_801)),
            "min_recency_months": int(recency_801.min()),
            "max_recency_months": int(recency_801.max()),
            "exact_cutoff_snapshot_count": n_exact_cutoff_801,
            "stale_pre_cutoff_snapshot_count": n_stale_cutoff_801,
        }
        if n_801 > 0
        else {"n_users": 0}
    )

    summary = json_safe(
        {
            "status": "PASS" if all(count_checks.values()) else "PASS_WITH_COUNT_MISMATCH_WARNING",
            "mission": "08-A",
            "task": "TaskC_HISTORICAL_PROFILE_RECENCY",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "train_profile_cutoff_date": int(train_cutoff),
            "decision_cutoff_date": int(decision_cutoff),
            "raw_rows_scanned": int(raw_rows_scanned),
            "cohort_rows_matched": int(cohort_rows_matched),
            "observed_counts": {
                "canonical_cohort": n_coh,
                "profile_present_oct": n_present_oct,
                "profile_absent_oct": n_absent_oct,
                "observed_after_oct_by_jan_cutoff": n_801,
                "observed_only_after_jan_cutoff": n_708,
                "never_observed_in_raw_panel": n_never,
            },
            "expected_counts": exp,
            "count_verification_checks": count_checks,
            "recency_summary_801": recency_stats_801,
            "source_file_hashes": {
                "per_user_metrics_nba_csv_sha256": sha256_file(p_metrics),
                "profiles_csv_sha256": sha256_file(p_profiles),
            },
            "artificial_state_reconstruction": False,
            "substitute_cohort_used": False,
            "individual_records_exported": False,
        }
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        atomic_write_csv(out_p / "HISTORICAL_PROFILE_RECENCY.csv", recency_df)
        atomic_write_json(out_p / "HISTORICAL_PROFILE_RECENCY_SUMMARY.json", summary)

    return {
        "recency_df": recency_df,
        "summary": summary,
    }
