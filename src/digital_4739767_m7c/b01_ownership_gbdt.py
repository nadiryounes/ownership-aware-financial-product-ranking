"""LOT B — B01: Leak-free Ownership-History GBDT baseline, bounded 18-config search plan, and honest comparison (Section 14)."""
from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HIST_GBDT_MAX_BINS = 255


def _sha256_cat_vocab(cat_vocab: dict[str, dict[str, int]]) -> str:
    """Deterministic SHA-256 digest of a cutoff categorical vocabulary mapping (never emits raw tokens)."""
    canonical = {
        str(col): sorted((str(tok), int(code)) for tok, code in mp.items())
        for col, mp in sorted(cat_vocab.items())
    }
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

from digital_4739767_m4.constants import (
    CATEGORICAL_PROFILE_COLS,
    FORBIDDEN_POLICY_FEATURES,
    STATE_ABSENT,
    STATE_NOT_OWNED,
    STATE_OWNED,
    STATE_UNKNOWN,
    NotTrainableError,
    TemporalLeakageError,
)
from digital_4739767_m4.evaluation import (
    RELEVANCE_AND_VARIETY_METRICS,
    aggregate_metrics,
    evaluate_independent_scalar,
    evaluate_vectorized,
)
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
    validate_supervised_inputs,
)
from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.pipeline_runner import (
    mature_training_origins_for_cutoff,
    scores_to_top5,
)
from digital_4739767_m4.temporal_panel import AsOfBundle, add_months_yyyymmdd, month_diff

from .a02_validation_audit import independent_select_winner
from .a03_statistical_repro import (
    independent_customer_clustered_inference,
    independent_holm_adjust,
    independent_paired_inference,
)
from .common import (
    AlignmentVerificationError,
    Mission07CStageManager,
    PrimaryRunContext,
    atomic_write_csv,
    json_safe,
)


def build_ownership_gbdt_search_plan() -> dict[str, Any]:
    """Build bounded 18-configuration hyperparameter grid for Ownership-History GBDT (<=24 budget)."""
    configs: list[dict[str, Any]] = []
    idx = 1
    for max_iter in (100, 200, 300):
        for lr in (0.05, 0.10):
            for max_leaf_nodes in (15, 31, 63):
                configs.append(
                    {
                        "configuration_id": f"ownership_gbdt_{idx:02d}",
                        "implementation": "sklearn.ensemble.HistGradientBoostingClassifier",
                        "max_iter": int(max_iter),
                        "learning_rate": float(lr),
                        "max_leaf_nodes": int(max_leaf_nodes),
                        "l2_regularization": 1.0,
                        "min_samples_leaf": 50,
                        "parameter_complexity": int(max_iter * max_leaf_nodes),
                    }
                )
                idx += 1
    return {
        "schema_version": "0.7.0-c-b01-v1",
        "family": "ownership_history_gbdt",
        "comparator_preserved_separately": "gradient_boosting",
        "selection_origin": "2015-07-28",
        "outer_cutoffs": ["2015-11-28", "2015-12-28", "2016-01-28"],
        "outer_horizon_months": 4,
        "tuning_seeds": [42],
        "fit_seeds": [42, 123, 2026],
        "tie_break_policy": "deterministic_proposed_v2",
        "tie_tol": 1e-6,
        "max_configs_budget": 24,
        "total_configs": len(configs),
        "unknown_state_handling": "preserve_unknown_and_absent_as_NaN_native_hist_gbdt_never_zero_imputed",
        "honest_reporting_rule": (
            "If ownership_history_gbdt outperforms HPRR on outer cutoffs, preserve and report that result in full."
        ),
        "explicit_configurations": configs,
    }


def _ownership_to_float_preserving_unknown(own_int8: np.ndarray) -> np.ndarray:
    """Convert int8 ownership states {-2, -1, 0, 1} to float32 preserving UNKNOWN (-1) and ABSENT (-2) as NaN."""
    arr = np.asarray(own_int8, dtype=np.int8)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    out[arr == STATE_NOT_OWNED] = 0.0
    out[arr == STATE_OWNED] = 1.0
    return out


@dataclass
class OwnershipHistorySnapshot:
    """Strictly leak-free pre-cutoff ownership-history state arrays aligned 1-to-1 to bundle.customer_ids."""

    origin_date: int
    product_ids: tuple[str, ...]
    customer_ids: tuple[str, ...]
    # User-level matrices/vectors aligned to bundle.customer_ids
    own_t0: np.ndarray                   # (N, P) float32 in {0.0, 1.0, NaN}
    own_lag1: np.ndarray                 # (N, P) float32 in {0.0, 1.0, NaN}
    own_lag2: np.ndarray                 # (N, P) float32 in {0.0, 1.0, NaN}
    own_lag3: np.ndarray                 # (N, P) float32 in {0.0, 1.0, NaN}
    obs_lag_mask: np.ndarray             # (N, 3) float32 observed indicators for t-1, t-2, t-3
    n_owned_t0: np.ndarray               # (N,) float32
    n_unknown_t0: np.ndarray             # (N,) float32
    n_owned_lags: np.ndarray             # (N, 3) float32 (NaN if lag unobserved)
    delta_owned_1m: np.ndarray           # (N,) float32
    delta_owned_3m: np.ndarray           # (N,) float32
    # Recent acquisitions & closures (user-level & per-product)
    user_acq_counts: np.ndarray          # (N, 4) float32 for windows [1m, 3m, 6m, all]
    user_close_counts: np.ndarray        # (N, 4) float32 for windows [1m, 3m, 6m, all]
    item_acq_3m: np.ndarray              # (N, P) float32
    item_acq_6m: np.ndarray              # (N, P) float32
    item_close_3m: np.ndarray            # (N, P) float32
    item_close_6m: np.ndarray            # (N, P) float32
    item_close_all: np.ndarray           # (N, P) float32
    item_ever_owned_prior: np.ndarray    # (N, P) float32 (1/0, NaN if no prior observation)
    item_months_since_owned: np.ndarray  # (N, P) float32 (NaN if never owned)
    item_months_since_change: np.ndarray # (N, P) float32 (NaN if no transition)
    user_months_since_acq: np.ndarray    # (N,) float32
    user_months_since_close: np.ndarray  # (N,) float32
    user_months_since_change: np.ndarray # (N,) float32
    # Incomplete-history & availability masks
    months_observed_count: np.ndarray    # (N,) float32
    history_span_months: np.ndarray      # (N,) float32
    observed_density: np.ndarray         # (N,) float32
    has_internal_gap: np.ndarray         # (N,) float32
    missing_months_last_6m: np.ndarray   # (N,) float32
    any_unknown_in_history: np.ndarray   # (N,) float32
    # Cutoff demographics (strictly as-of <= origin_date)
    num_demographics: np.ndarray         # (N, 6) float32: age, seniority, income, 3 missing flags
    cat_demographics: np.ndarray         # (N, 5) float32: as-of encoded categorical codes
    prod_as_of_pop: np.ndarray           # (P,) float32
    fit_cutoff_date: int | None = None
    cat_vocab_digest: str = ""
    cat_vocab: dict[str, dict[str, int]] | None = None

    @classmethod
    def from_panel(
        cls,
        panel_df: pd.DataFrame,
        bundle: AsOfBundle,
        *,
        cat_vocab: dict[str, dict[str, int]] | None = None,
        fit_cutoff_date: int | None = None,
    ) -> tuple["OwnershipHistorySnapshot", dict[str, dict[str, int]]]:
        """Construct strictly leak-free ownership-history features from records with date_int <= bundle.origin_date."""
        bundle.assert_no_future_leakage()
        orig = int(bundle.origin_date)
        eff_fit_cutoff = int(fit_cutoff_date) if fit_cutoff_date is not None else orig
        if orig > eff_fit_cutoff:
            raise TemporalLeakageError(
                f"Snapshot origin_date {orig} exceeds fit_cutoff_date {eff_fit_cutoff}."
            )
        sub = panel_df.loc[panel_df["date_int"] <= orig].copy()
        if sub.empty:
            raise ValueError(f"No panel records <= {orig}.")
        if int(sub["date_int"].max()) > orig:
            raise TemporalLeakageError("Post-cutoff record entered OwnershipHistorySnapshot.")

        sub["customer_id"] = sub["customer_id"].astype(str)
        sub["date_int"] = sub["date_int"].astype(int)
        n_users = len(bundle.customer_ids)
        n_items = len(bundle.product_ids)
        uid_map = {cid: i for i, cid in enumerate(bundle.customer_ids)}
        u_all = sub["customer_id"].map(uid_map)
        valid_u = u_all.notna()
        sub = sub.loc[valid_u].copy()
        u_idx = u_all.loc[valid_u].to_numpy(dtype=np.int64)
        d_arr = sub["date_int"].to_numpy(dtype=np.int64)

        prod_raw = sub[list(bundle.product_ids)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        is_unk = np.isnan(prod_raw)
        is_own = (prod_raw == 1.0)

        # Current ownership at t0 (preserving unknown/absent as NaN)
        own_t0 = _ownership_to_float_preserving_unknown(bundle.ownership_state)
        n_owned_t0 = (bundle.ownership_state == STATE_OWNED).sum(axis=1).astype(np.float32)
        n_unknown_t0 = (
            (bundle.ownership_state == STATE_UNKNOWN) | (bundle.ownership_state == STATE_ABSENT)
        ).sum(axis=1).astype(np.float32)

        # Lagged ownership states at t-1, t-2, t-3 (NaN when unobserved or unknown!)
        lag_dates = [add_months_yyyymmdd(orig, -k) for k in (1, 2, 3)]
        lag_mats = [np.full((n_users, n_items), np.nan, dtype=np.float32) for _ in range(3)]
        obs_lag_mask = np.zeros((n_users, 3), dtype=np.float32)
        n_owned_lags = np.full((n_users, 3), np.nan, dtype=np.float32)

        for k_idx, ld in enumerate(lag_dates):
            m_ld = d_arr == int(ld)
            if m_ld.any():
                ul = u_idx[m_ld]
                pl = prod_raw[m_ld]
                lag_mats[k_idx][ul] = pl  # NaN preserved directly!
                obs_lag_mask[ul, k_idx] = 1.0
                n_owned_lags[ul, k_idx] = np.nansum(pl == 1.0, axis=1).astype(np.float32)

        delta_1m = np.where(obs_lag_mask[:, 0] > 0.5, n_owned_t0 - n_owned_lags[:, 0], np.nan).astype(np.float32)
        delta_3m = np.where(obs_lag_mask[:, 2] > 0.5, n_owned_t0 - n_owned_lags[:, 2], np.nan).astype(np.float32)

        # Prior ever-owned, months since last owned, any unknown in history (strictly <= origin_date)
        any_unknown_hist = np.zeros(n_users, dtype=np.float32)
        row_has_unk = is_unk.any(axis=1)
        if row_has_unk.any():
            any_unknown_hist[u_idx[row_has_unk]] = 1.0

        # Months ago for each panel row (0 at origin_date, >0 before origin_date)
        m_ago = ((orig // 10000) - (d_arr // 10000)) * 12 + (((orig // 100) % 100) - ((d_arr // 100) % 100))
        prior_mask = m_ago >= 1  # strictly before origin_date
        has_prior_obs = np.zeros(n_users, dtype=bool)
        if prior_mask.any():
            has_prior_obs[u_idx[prior_mask]] = True

        item_ever_owned = np.full((n_users, n_items), np.nan, dtype=np.float32)
        item_ever_owned[has_prior_obs] = 0.0
        item_months_since_owned = np.full((n_users, n_items), np.nan, dtype=np.float32)

        # Process rows in chronological order so latest owned date strictly <= origin_date wins
        if prior_mask.any():
            p_u = u_idx[prior_mask]
            p_m = m_ago[prior_mask].astype(np.float32)
            p_own = is_own[prior_mask]
            # Sort by descending m_ago (oldest first -> newest overwrites)
            ord_chrono = np.argsort(-p_m, kind="mergesort")
            p_u_s = p_u[ord_chrono]
            p_m_s = p_m[ord_chrono]
            p_own_s = p_own[ord_chrono]
            r_pos, j_pos = np.nonzero(p_own_s)
            if len(r_pos):
                item_ever_owned[p_u_s[r_pos], j_pos] = 1.0
                item_months_since_owned[p_u_s[r_pos], j_pos] = p_m_s[r_pos]

        # Transitions strictly <= origin_date from bundle.transition_events
        user_acq = np.zeros((n_users, 4), dtype=np.float32)
        user_close = np.zeros((n_users, 4), dtype=np.float32)
        item_acq_3m = np.zeros((n_users, n_items), dtype=np.float32)
        item_acq_6m = np.zeros((n_users, n_items), dtype=np.float32)
        item_close_3m = np.zeros((n_users, n_items), dtype=np.float32)
        item_close_6m = np.zeros((n_users, n_items), dtype=np.float32)
        item_close_all = np.zeros((n_users, n_items), dtype=np.float32)
        item_months_since_change = np.full((n_users, n_items), np.nan, dtype=np.float32)
        user_months_since_acq = np.full(n_users, np.nan, dtype=np.float32)
        user_months_since_close = np.full(n_users, np.nan, dtype=np.float32)
        user_months_since_change = np.full(n_users, np.nan, dtype=np.float32)

        ev = bundle.transition_events
        if not ev.empty:
            if int(ev["date_int"].max()) > orig:
                raise TemporalLeakageError("Post-cutoff transition event detected.")
            ev_u = ev["customer_id"].astype(str).map(uid_map).to_numpy(dtype=np.int64)
            ev_j = ev["product_idx"].to_numpy(dtype=np.int64)
            ev_d = ev["date_int"].to_numpy(dtype=np.int64)
            ev_t = ev["transition_type"].astype(str).to_numpy()
            ev_age = (((orig // 10000) - (ev_d // 10000)) * 12 + (((orig // 100) % 100) - ((ev_d // 100) % 100))).astype(np.int64)

            is_acq_ev = (ev_t == "certain_acquisition") | (ev_t == "certain_reacquisition")
            is_close_ev = ev_t == "certain_closure"
            is_known_change = is_acq_ev | is_close_ev

            for mask_ev, u_target, i3, i6, i_all, u_rec in (
                (is_acq_ev, user_acq, item_acq_3m, item_acq_6m, None, user_months_since_acq),
                (is_close_ev, user_close, item_close_3m, item_close_6m, item_close_all, user_months_since_close),
            ):
                if not mask_ev.any():
                    continue
                eu = ev_u[mask_ev]
                ej = ev_j[mask_ev]
                ea = ev_age[mask_ev]
                np.add.at(u_target[:, 3], eu, 1.0)
                m1 = ea <= 0  # occurred at exact origin month (t-1 -> t)
                m3 = ea <= 2  # last 3 transition months
                m6 = ea <= 5  # last 6 transition months
                if m1.any():
                    np.add.at(u_target[:, 0], eu[m1], 1.0)
                if m3.any():
                    np.add.at(u_target[:, 1], eu[m3], 1.0)
                    np.add.at(i3, (eu[m3], ej[m3]), 1.0)
                if m6.any():
                    np.add.at(u_target[:, 2], eu[m6], 1.0)
                    np.add.at(i6, (eu[m6], ej[m6]), 1.0)
                if i_all is not None:
                    np.add.at(i_all, (eu, ej), 1.0)
                # Minimum age (most recent event)
                ord_desc = np.argsort(-ea, kind="mergesort")
                u_rec[eu[ord_desc]] = ea[ord_desc].astype(np.float32)

            if is_known_change.any():
                cu = ev_u[is_known_change]
                cj = ev_j[is_known_change]
                ca = ev_age[is_known_change]
                ord_desc = np.argsort(-ca, kind="mergesort")
                user_months_since_change[cu[ord_desc]] = ca[ord_desc].astype(np.float32)
                item_months_since_change[cu[ord_desc], cj[ord_desc]] = ca[ord_desc].astype(np.float32)

        # Incomplete-history & observation availability masks from bundle.observed_months_mask
        obs_m = bundle.observed_months_mask  # (N, T_cal) bool
        t_cal = obs_m.shape[1]
        months_obs = bundle.months_observed_count.astype(np.float32)
        first_idx = np.argmax(obs_m, axis=1)
        last_idx = (t_cal - 1) - np.argmax(obs_m[:, ::-1], axis=1)
        any_obs = obs_m.any(axis=1)
        span = np.where(any_obs, (last_idx - first_idx + 1), 0).astype(np.float32)
        density = np.where(span > 0, months_obs / np.maximum(span, 1.0), 0.0).astype(np.float32)
        has_gap = (months_obs < span).astype(np.float32)
        last6_w = min(6, t_cal)
        missing_last_6m = (float(last6_w) - obs_m[:, -last6_w:].sum(axis=1)).astype(np.float32)

        # Cutoff demographics (strictly <= origin_date)
        prof = bundle.profiles
        age_v = pd.to_numeric(prof.get("age", pd.Series(np.nan, index=prof.index)), errors="coerce").to_numpy(dtype=np.float32)
        sen_v = pd.to_numeric(prof.get("seniority_months", pd.Series(np.nan, index=prof.index)), errors="coerce").to_numpy(dtype=np.float32)
        sen_v = np.where(sen_v < 0, np.nan, sen_v).astype(np.float32)
        inc_v = pd.to_numeric(prof.get("income", pd.Series(np.nan, index=prof.index)), errors="coerce").to_numpy(dtype=np.float32)
        num_demo = np.column_stack(
            [
                age_v,
                sen_v,
                inc_v,
                np.isnan(age_v).astype(np.float32),
                np.isnan(sen_v).astype(np.float32),
                np.isnan(inc_v).astype(np.float32),
            ]
        )

        # As-of categorical vocabulary (fitted ONLY on exact-snapshot cutoff users if cat_vocab is None)
        if cat_vocab is not None:
            missing_cols = [c for c in CATEGORICAL_PROFILE_COLS if c not in cat_vocab]
            if missing_cols:
                raise ValueError(
                    f"Provided cat_vocab is incomplete (missing columns: {missing_cols}); refusing silent local fallback."
                )
        vocab_out: dict[str, dict[str, int]] = {}
        cat_cols_mat = np.zeros((n_users, len(CATEGORICAL_PROFILE_COLS)), dtype=np.float32)
        fit_mask = bundle.exact_snapshot_mask if bundle.exact_snapshot_mask.any() else np.ones(n_users, dtype=bool)
        for ci, col in enumerate(CATEGORICAL_PROFILE_COLS):
            if col in prof.columns:
                ser = prof[col].astype(object)
                vals = ser.where(ser.notna() & (ser.astype(str).str.strip() != ""), "__MISSING__").astype(str).to_numpy()
            else:
                vals = np.full(n_users, "__MISSING__", dtype=object)
            if cat_vocab is not None:
                mp = {str(k): int(v) for k, v in cat_vocab[col].items()}
                if "__MISSING__" not in mp:
                    raise ValueError(f"Provided cat_vocab[{col!r}] must contain explicit '__MISSING__' code.")
                expected_codes = set(range(len(mp)))
                if set(mp.values()) != expected_codes:
                    raise ValueError(
                        f"Provided cat_vocab[{col!r}] must map contiguously to 0..{len(mp) - 1} to prevent unknown-code collision."
                    )
            else:
                uniq = sorted(set(vals[fit_mask].tolist()) | {"__MISSING__"})
                mp = {k: idx_k for idx_k, k in enumerate(uniq)}
            if len(mp) >= HIST_GBDT_MAX_BINS:
                raise ValueError(
                    f"Categorical column {col!r} cardinality {len(mp)} + unknown sentinel exceeds HistGradientBoosting max_bins ({HIST_GBDT_MAX_BINS})."
                )
            vocab_out[col] = dict(mp)
            unk_code = float(len(mp))
            cat_cols_mat[:, ci] = np.array([float(mp.get(str(v), unk_code)) for v in vals], dtype=np.float32)

        vocab_digest = _sha256_cat_vocab(vocab_out)
        prod_pop, _, _, _ = bundle.cached_hprr_static_arrays()

        return (
            cls(
                origin_date=orig,
                product_ids=bundle.product_ids,
                customer_ids=bundle.customer_ids,
                own_t0=own_t0,
                own_lag1=lag_mats[0],
                own_lag2=lag_mats[1],
                own_lag3=lag_mats[2],
                obs_lag_mask=obs_lag_mask,
                n_owned_t0=n_owned_t0,
                n_unknown_t0=n_unknown_t0,
                n_owned_lags=n_owned_lags,
                delta_owned_1m=delta_1m,
                delta_owned_3m=delta_3m,
                user_acq_counts=user_acq,
                user_close_counts=user_close,
                item_acq_3m=item_acq_3m,
                item_acq_6m=item_acq_6m,
                item_close_3m=item_close_3m,
                item_close_6m=item_close_6m,
                item_close_all=item_close_all,
                item_ever_owned_prior=item_ever_owned,
                item_months_since_owned=item_months_since_owned,
                item_months_since_change=item_months_since_change,
                user_months_since_acq=user_months_since_acq,
                user_months_since_close=user_months_since_close,
                user_months_since_change=user_months_since_change,
                months_observed_count=months_obs,
                history_span_months=span,
                observed_density=density,
                has_internal_gap=has_gap,
                missing_months_last_6m=missing_last_6m,
                any_unknown_in_history=any_unknown_hist,
                num_demographics=num_demo,
                cat_demographics=cat_cols_mat,
                prod_as_of_pop=prod_pop.astype(np.float32),
                fit_cutoff_date=eff_fit_cutoff,
                cat_vocab_digest=vocab_digest,
                cat_vocab=vocab_out,
            ),
            vocab_out,
        )

    def feature_names(self) -> tuple[list[str], list[int]]:
        names: list[str] = []
        cat_indices: list[int] = []
        # 1. Candidate product identity (categorical)
        cat_indices.append(len(names))
        names.append("cand_item_idx")
        names.append("cand_as_of_popularity")
        # 2. Candidate-specific ownership history & recency
        names.extend(
            [
                "cand_own_lag1",
                "cand_own_lag2",
                "cand_own_lag3",
                "cand_ever_owned_prior",
                "cand_acq_3m",
                "cand_acq_6m",
                "cand_close_3m",
                "cand_close_6m",
                "cand_close_all",
                "cand_months_since_last_owned",
                "cand_months_since_last_change",
            ]
        )
        # 3. Full P-product ownership state vector at t0 + lags t-1, t-2, t-3
        for pid in self.product_ids:
            names.append(f"own_t0_{pid}")
        for lag_k in (1, 2, 3):
            for pid in self.product_ids:
                names.append(f"own_lag{lag_k}_{pid}")
        # 4. Portfolio totals, lag availability masks, deltas, recent acq/close, recency, history masks
        names.extend(
            [
                "obs_lag_1",
                "obs_lag_2",
                "obs_lag_3",
                "n_owned_t0",
                "n_unknown_t0",
                "n_owned_lag1",
                "n_owned_lag2",
                "n_owned_lag3",
                "delta_owned_1m",
                "delta_owned_3m",
                "user_acq_1m",
                "user_acq_3m",
                "user_acq_6m",
                "user_acq_all",
                "user_close_1m",
                "user_close_3m",
                "user_close_6m",
                "user_close_all",
                "user_months_since_acq",
                "user_months_since_close",
                "user_months_since_change",
                "months_observed_count",
                "history_span_months",
                "observed_density",
                "has_internal_gap",
                "missing_months_last_6m",
                "any_unknown_in_history",
                "age",
                "seniority_months",
                "income",
                "age_is_missing",
                "seniority_is_missing",
                "income_is_missing",
            ]
        )
        for col in CATEGORICAL_PROFILE_COLS:
            cat_indices.append(len(names))
            names.append(f"cat_{col}")

        forbidden = FORBIDDEN_POLICY_FEATURES & set(names)
        if forbidden:
            raise RuntimeError(f"Forbidden policy features in OwnershipHistorySnapshot: {forbidden}")
        return names, cat_indices

    def build_pair_matrix(self, user_indices: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        """Assemble dense float32 feature matrix for arbitrary (user_idx, item_idx) pairs."""
        u = np.asarray(user_indices, dtype=np.int64)
        j = np.asarray(item_indices, dtype=np.int64)
        if len(u) != len(j):
            raise ValueError("user_indices and item_indices length mismatch.")
        blocks = [
            j.astype(np.float32)[:, None],
            self.prod_as_of_pop[j][:, None],
            self.own_lag1[u, j][:, None],
            self.own_lag2[u, j][:, None],
            self.own_lag3[u, j][:, None],
            self.item_ever_owned_prior[u, j][:, None],
            self.item_acq_3m[u, j][:, None],
            self.item_acq_6m[u, j][:, None],
            self.item_close_3m[u, j][:, None],
            self.item_close_6m[u, j][:, None],
            self.item_close_all[u, j][:, None],
            self.item_months_since_owned[u, j][:, None],
            self.item_months_since_change[u, j][:, None],
            self.own_t0[u],
            self.own_lag1[u],
            self.own_lag2[u],
            self.own_lag3[u],
            self.obs_lag_mask[u],
            self.n_owned_t0[u][:, None],
            self.n_unknown_t0[u][:, None],
            self.n_owned_lags[u],
            self.delta_owned_1m[u][:, None],
            self.delta_owned_3m[u][:, None],
            self.user_acq_counts[u],
            self.user_close_counts[u],
            self.user_months_since_acq[u][:, None],
            self.user_months_since_close[u][:, None],
            self.user_months_since_change[u][:, None],
            self.months_observed_count[u][:, None],
            self.history_span_months[u][:, None],
            self.observed_density[u][:, None],
            self.has_internal_gap[u][:, None],
            self.missing_months_last_6m[u][:, None],
            self.any_unknown_in_history[u][:, None],
            self.num_demographics[u],
            self.cat_demographics[u],
        ]
        return np.hstack(blocks).astype(np.float32, copy=False)


class OwnershipHistoryGBDTRanker:
    """Distinct ownership-history HistGradientBoosting baseline (Section 14 / B01)."""

    name = "ownership_history_gbdt"

    def __init__(
        self,
        *,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        l2_regularization: float = 1.0,
        min_samples_leaf: int = 50,
        random_state: int = 42,
    ) -> None:
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.l2_regularization = float(l2_regularization)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state)
        self.training_status_ = "UNFITTED"

    def _resolve_cutoff_snapshots_and_matrix(
        self,
        inference_bundle: AsOfBundle,
        panel_df: pd.DataFrame,
        supervised_pairs: pd.DataFrame,
        supervised_bundles: dict[int, AsOfBundle],
        *,
        snapshot_cache: dict[Any, OwnershipHistorySnapshot] | None = None,
        strict_corrected_mode: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Validate temporal maturity and assemble cutoff-consistent training/inference snapshots.

        Enforces one single as-of categorical vocabulary fitted strictly on `inference_bundle`
        (`date <= fit_cutoff_date`) across inference and every mature training origin.
        Cache entries are strictly keyed by `(fit_cutoff, origin_date, cat_vocab_digest)` so
        snapshots can be reused across seeds within the same cutoff when inputs match, but can
        never bleed across different cutoffs or vocabularies and never fall back to `cat_vocab=None`.
        """
        inference_bundle.assert_no_future_leakage()
        if supervised_pairs is None or supervised_pairs.empty or supervised_pairs["label"].nunique() < 2:
            self.training_status_ = "NOT_TRAINABLE"
            raise NotTrainableError("OwnershipHistoryGBDTRanker requires non-empty two-class supervised_pairs.")

        fit_cutoff = int(inference_bundle.origin_date)

        # Mandatory pre-fit temporal maturity check!
        self.supervised_validation_ = validate_supervised_inputs(
            fit_cutoff_date=fit_cutoff,
            pairs_df=supervised_pairs,
            supervised_bundles=supervised_bundles,
            inference_product_ids=inference_bundle.product_ids,
            strict_corrected_mode=strict_corrected_mode,
        )

        # Resolve cutoff-local inference snapshot and reference categorical vocabulary (NEVER sets cat_vocab=None)
        snap_cache: dict[Any, OwnershipHistorySnapshot] = snapshot_cache if snapshot_cache is not None else {}
        inf_key = ("cutoff_inf", fit_cutoff)
        cand_inf = snap_cache.get(inf_key)
        if (
            cand_inf is not None
            and int(cand_inf.origin_date) == fit_cutoff
            and cand_inf.fit_cutoff_date == fit_cutoff
            and cand_inf.cat_vocab is not None
            and bool(cand_inf.cat_vocab_digest)
            and cand_inf.customer_ids == inference_bundle.customer_ids
            and cand_inf.product_ids == inference_bundle.product_ids
        ):
            self.inference_snapshot_ = cand_inf
            cat_vocab = cand_inf.cat_vocab
            vocab_digest = cand_inf.cat_vocab_digest
        else:
            self.inference_snapshot_, cat_vocab = OwnershipHistorySnapshot.from_panel(
                panel_df,
                inference_bundle,
                cat_vocab=None,
                fit_cutoff_date=fit_cutoff,
            )
            vocab_digest = self.inference_snapshot_.cat_vocab_digest
            snap_cache[inf_key] = self.inference_snapshot_
            snap_cache[(fit_cutoff, fit_cutoff, vocab_digest)] = self.inference_snapshot_

        self.fit_cutoff_date_ = fit_cutoff
        self.cat_vocab_digest_ = vocab_digest
        self.feature_names_, self.categorical_feature_indices_ = self.inference_snapshot_.feature_names()
        self.n_items_ = len(inference_bundle.product_ids)

        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        sw_parts: list[np.ndarray] = []
        training_origin_vocab_digests: dict[int, str] = {}

        for orig, grp in supervised_pairs.groupby("origin_date", sort=True):
            o_int = int(orig)
            b_o = supervised_bundles[o_int]
            orig_key = (fit_cutoff, o_int, vocab_digest)
            cand_o = snap_cache.get(orig_key)
            if (
                cand_o is not None
                and int(cand_o.origin_date) == o_int
                and cand_o.fit_cutoff_date == fit_cutoff
                and cand_o.cat_vocab_digest == vocab_digest
                and cand_o.customer_ids == b_o.customer_ids
                and cand_o.product_ids == b_o.product_ids
            ):
                snap_o = cand_o
            else:
                snap_o, _ = OwnershipHistorySnapshot.from_panel(
                    panel_df,
                    b_o,
                    cat_vocab=cat_vocab,
                    fit_cutoff_date=fit_cutoff,
                )
                snap_cache[orig_key] = snap_o

            if snap_o.cat_vocab_digest != vocab_digest or snap_o.fit_cutoff_date != fit_cutoff:
                raise AlignmentVerificationError(
                    f"Categorical vocabulary mismatch for training origin {o_int} at cutoff {fit_cutoff}: "
                    f"snap_digest={snap_o.cat_vocab_digest}, cutoff_digest={vocab_digest}."
                )
            training_origin_vocab_digests[o_int] = snap_o.cat_vocab_digest
            u_g = grp["user_idx"].to_numpy(dtype=np.int64)
            j_g = grp["item_idx"].to_numpy(dtype=np.int64)
            x_parts.append(snap_o.build_pair_matrix(u_g, j_g))
            y_parts.append(grp["label"].to_numpy(dtype=np.int64))
            if "sample_weight" in grp.columns:
                sw_parts.append(grp["sample_weight"].to_numpy(dtype=np.float64))

        self.training_origin_vocab_digests_ = training_origin_vocab_digests
        x_train = np.vstack(x_parts)
        y_train = np.concatenate(y_parts)
        sw_train = np.concatenate(sw_parts) if sw_parts else None
        return x_train, y_train, sw_train

    def fit(
        self,
        inference_bundle: AsOfBundle,
        panel_df: pd.DataFrame,
        supervised_pairs: pd.DataFrame,
        supervised_bundles: dict[int, AsOfBundle],
        *,
        snapshot_cache: dict[Any, OwnershipHistorySnapshot] | None = None,
        strict_corrected_mode: bool = True,
    ) -> "OwnershipHistoryGBDTRanker":
        x_train, y_train, sw_train = self._resolve_cutoff_snapshots_and_matrix(
            inference_bundle,
            panel_df,
            supervised_pairs,
            supervised_bundles,
            snapshot_cache=snapshot_cache,
            strict_corrected_mode=strict_corrected_mode,
        )

        self.model_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=self.l2_regularization,
            min_samples_leaf=self.min_samples_leaf,
            categorical_features=self.categorical_feature_indices_,
            random_state=self.random_state,
        )
        self.model_.fit(x_train, y_train, sample_weight=sw_train)
        self.training_status_ = "TRAINED"
        self.training_origins_ = self.supervised_validation_["origins"]
        self.n_training_rows_ = int(len(y_train))
        return self

    def score_batch(self, user_indices: np.ndarray, *, chunk_users: int = 2000) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64)
        n_q = len(u_arr)
        if n_q == 0:
            return np.empty((0, self.n_items_), dtype=np.float64)
        out = np.empty((n_q, self.n_items_), dtype=np.float64)
        items_tile = np.arange(self.n_items_, dtype=np.int64)
        for start in range(0, n_q, int(chunk_users)):
            end = min(n_q, start + int(chunk_users))
            sub_u = u_arr[start:end]
            m = len(sub_u)
            u_rep = np.repeat(sub_u, self.n_items_)
            j_rep = np.tile(items_tile, m)
            x_blk = self.inference_snapshot_.build_pair_matrix(u_rep, j_rep)
            probs = self.model_.predict_proba(x_blk)[:, 1]
            out[start:end] = probs.reshape(m, self.n_items_)
        return out


def run_b01_ownership_gbdt_experiment(
    ctx: PrimaryRunContext,
    output_dir: Path,
    *,
    search_plan_b01: dict[str, Any] | None = None,
    protected_paths: list[Path | None] | None = None,
    max_positive_pairs: int | None = None,
    interrupt_after_steps: int | None = None,
    emit_terminal_progress: bool = False,
) -> dict[str, Any]:
    """Execute validation-only tuning (2015-07-28) + frozen outer 3x3 evaluation for Ownership-History GBDT."""
    if ctx.panel_df is None or ctx.products_df is None:
        raise RuntimeError("B01 requires panel_df and products_df.")

    plan = search_plan_b01 or build_ownership_gbdt_search_plan()
    cfgs = list(plan["explicit_configurations"])
    category_codes = pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    eff_max_pos = max_positive_pairs if max_positive_pairs is not None else rt_hw.get("max_positive_pairs", 50000)
    neg_per_pos = int(rt_hw.get("negatives_per_positive", 4))

    working_dir = Path(output_dir).resolve() / ".working_arrays_b01"
    working_dir.mkdir(parents=True, exist_ok=True)

    def _fit_and_eval_one(
        cfg: dict[str, Any],
        orig: int,
        seed: int,
        cutoff_cache: dict[Any, OwnershipHistorySnapshot],
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        eval_bundle = ctx.get_bundle(orig)
        eval_outcomes = ctx.get_outcomes(orig)
        coh = ctx.get_cohort(orig)
        c_idx = coh.selected_user_indices
        elig = eval_bundle.eligible_candidates[c_idx]
        truth = eval_outcomes.corrected_targets[c_idx]
        uncensored = eval_outcomes.uncensored_mask[c_idx]

        mature_origins = mature_training_origins_for_cutoff(panel_dates, orig, ctx.horizon_months)
        origin_pairs = [(ctx.get_bundle(o), ctx.get_outcomes(o)) for o in mature_origins]
        sup_bundles = {o: b for (b, _), o in zip(origin_pairs, mature_origins)}
        ns_cfg = NegativeSamplingConfig(
            mode="corrected_temporal",
            negatives_per_positive=neg_per_pos,
            replace=False,
            distribution="uniform",
            max_positive_pairs=eff_max_pos,
            exclude_censored_horizons=True,
            require_exact_origin_snapshot=True,
            weighting="unit",
            random_state=int(seed),
        )
        sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(origin_pairs, ns_cfg, fit_cutoff_date=orig)
        t0 = time.perf_counter()
        model = OwnershipHistoryGBDTRanker(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            l2_regularization=float(cfg["l2_regularization"]),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 50)),
            random_state=int(seed),
        ).fit(
            eval_bundle,
            ctx.panel_df,
            sup_pairs,
            sup_bundles,
            snapshot_cache=cutoff_cache,
            strict_corrected_mode=True,
        )
        scores = model.score_batch(c_idx)
        fit_seconds = round(time.perf_counter() - t0, 4)

        recs = scores_to_top5(scores, elig, top_n=5)
        pu = evaluate_vectorized(recs, truth, category_codes, eligible_candidates=elig)
        oracle = evaluate_independent_scalar(recs, truth, category_codes, eligible_candidates=elig)
        odiff = float(np.max(np.abs(pu - oracle)))
        if odiff > 1e-12:
            raise AssertionError(f"B01 scalar oracle mismatch ({odiff:.3e}).")
        agg = aggregate_metrics(pu, recs, len(ctx.product_ids), eligible_candidates=elig, uncensored_mask=uncensored)
        rec_out = {
            "status": "TRAINED",
            "family": "ownership_history_gbdt",
            "configuration_id": str(cfg["configuration_id"]),
            "origin_date": int(orig),
            "seed": int(seed),
            "fit_seconds": fit_seconds,
            "parameter_complexity": int(cfg["parameter_complexity"]),
            "supervised_rows": int(len(sup_pairs)),
            "supervised_pair_sha256": sup_diag["pair_sha256"],
            "n_features": len(model.feature_names_),
            "cohort_sha256": coh.cohort_sha256,
            "cat_vocab_digest": model.cat_vocab_digest_,
            "encoding_cache_scope": "cutoff_local_verified",
            "oracle_max_abs_diff": odiff,
            "metrics": agg,
        }
        return rec_out, pu, scores

    with Mission07CStageManager(
        output_dir,
        stage_name="lot_b_b01_ownership_gbdt",
        protected_paths=protected_paths or [ctx.primary_run_dir, ctx.cache_reader.cache_dir],
        run_fingerprint={
            "plan": plan,
            "max_positive_pairs": eff_max_pos,
            "outer_origins": ctx.outer_origins,
            "encoding_cache_scope": "cutoff_local_verified",
        },
        interrupt_after_steps=interrupt_after_steps,
        emit_terminal_progress=emit_terminal_progress,
    ) as mgr:
        # 1. Validation-only tuning strictly at validation_origin (2015-07-28) with cutoff-local cache
        val_cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}
        val_candidates: list[dict[str, Any]] = []
        for cfg in cfgs:
            cid = str(cfg["configuration_id"])
            res_v = mgr.run_step(
                f"b01_val_{cid}_seed42",
                lambda _c=cfg: _fit_and_eval_one(_c, ctx.validation_origin, 42, val_cutoff_cache)[0],
            )
            val_candidates.append(
                {
                    "configuration_id": cid,
                    "status": res_v["status"],
                    "validation_ndcg@5": float(res_v["metrics"]["ndcg@5"]),
                    "parameter_complexity": int(res_v["parameter_complexity"]),
                    "fit_seconds": float(res_v["fit_seconds"]),
                    "config": cfg,
                    "metrics": res_v["metrics"],
                }
            )
        del val_cutoff_cache
        gc.collect()

        sel = independent_select_winner(
            val_candidates,
            tie_tol=float(plan.get("tie_tol", 1e-6)),
            policy="deterministic_proposed_v2",
        )
        winner_id = sel["winner_configuration_id"]
        winner_cfg = next(c for c in cfgs if str(c["configuration_id"]) == winner_id)

        # 2. Frozen outer evaluation across 3 cutoffs x 3 seeds (fresh cutoff-local cache per cutoff!)
        outer_rows: list[dict[str, Any]] = []
        ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")
        b01_cust_ndcg: dict[int, tuple[np.ndarray, tuple[str, ...]]] = {}

        for orig in ctx.outer_origins:
            outer_cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}
            coh = ctx.get_cohort(orig)
            per_seed_vecs: list[np.ndarray] = []
            for seed in ctx.fit_seeds:
                step_id = f"b01_outer_orig_{orig}_cfg_{winner_id}_seed_{seed}"
                pu_path = working_dir / f"{step_id}_pu.npy"

                def _do_outer(_o=orig, _s=seed, _pp=pu_path, _cc=outer_cutoff_cache):
                    rec_o, pu_o, _ = _fit_and_eval_one(winner_cfg, _o, _s, _cc)
                    np.save(_pp, np.asarray(pu_o, dtype=np.float64))
                    return rec_o

                res_o = mgr.run_step(step_id, _do_outer, expected_outputs=[pu_path])
                pu_loaded = np.load(pu_path, allow_pickle=False)
                per_seed_vecs.append(pu_loaded[:, ndcg_col])
                outer_rows.append(
                    {
                        "family": "ownership_history_gbdt",
                        "configuration_id": winner_id,
                        "origin_date": int(orig),
                        "seed": int(seed),
                        "fit_seconds": float(res_o["fit_seconds"]),
                        "supervised_rows": int(res_o["supervised_rows"]),
                        **{m: float(res_o["metrics"][m]) for m in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length")},
                    }
                )
            b01_cust_ndcg[orig] = (np.mean(np.vstack(per_seed_vecs), axis=0), coh.selected_customer_ids)
            del outer_cutoff_cache
            gc.collect()

        # 3. Honest paired comparison against BOTH HPRR and existing gradient_boosting
        checkpoints = ctx.load_all_checkpoints()
        comp_rows: list[dict[str, Any]] = []
        pooled_infs: list[tuple[str, dict[str, Any]]] = []
        for comp_fam in ("hprr", "gradient_boosting"):
            orig_deltas: dict[int, dict[str, float]] = {}
            for orig in ctx.outer_origins:
                seed_mats = []
                for seed in ctx.fit_seeds:
                    matches = [
                        (k, r)
                        for k, r in checkpoints.items()
                        if r.get("step") == "outer_eval"
                        and str(r["hierarchy"]["family"]) == comp_fam
                        and int(r["hierarchy"]["origin"]) == orig
                        and int(r["hierarchy"]["seed"]) == seed
                    ]
                    if matches:
                        k_m, r_m = matches[0]
                        arr = ctx.load_working_array(k_m, str(r_m["result"]["per_user_metrics_sha256"]))
                        seed_mats.append(arr[:, ndcg_col])
                if len(seed_mats) != len(ctx.fit_seeds):
                    continue
                comp_avg = np.mean(np.vstack(seed_mats), axis=0)
                b01_avg, cids = b01_cust_ndcg[orig]
                diff = b01_avg - comp_avg  # positive => ownership_history_gbdt beats comparator!
                orig_deltas[orig] = {cid: float(dv) for cid, dv in zip(cids, diff)}
                inf_o = independent_paired_inference(
                    diff,
                    seed=ctx.statistics_seed,
                    bootstrap=ctx.bootstrap_replications,
                    permutations=ctx.permutation_replications,
                )
                comp_rows.append(
                    {
                        "scope": "per_origin",
                        "origin_date": str(orig),
                        "model_a": "ownership_history_gbdt",
                        "model_b": comp_fam,
                        "direction": "ownership_history_gbdt_minus_comparator",
                        "metric": "ndcg@5",
                        **inf_o,
                        "holm_adjusted_p": None,
                    }
                )
            if len(orig_deltas) == len(ctx.outer_origins):
                inf_p = independent_customer_clustered_inference(
                    orig_deltas,
                    seed=ctx.statistics_seed,
                    bootstrap=ctx.bootstrap_replications,
                    permutations=ctx.permutation_replications,
                )
                pooled_infs.append((comp_fam, inf_p))

        if pooled_infs:
            adjs = independent_holm_adjust([inf["raw_p"] for _, inf in pooled_infs])
            for (comp_fam, inf), hp in zip(pooled_infs, adjs):
                comp_rows.append(
                    {
                        "scope": "multi_origin_customer_clustered",
                        "origin_date": ";".join(str(o) for o in ctx.outer_origins),
                        "model_a": "ownership_history_gbdt",
                        "model_b": comp_fam,
                        "direction": "ownership_history_gbdt_minus_comparator",
                        "metric": "ndcg@5",
                        **inf,
                        "holm_adjusted_p": float(hp),
                    }
                )

        outer_df = pd.DataFrame(outer_rows)
        comp_df = pd.DataFrame(comp_rows)
        summary = json_safe(
            {
                "status": "PASS",
                "task": "B01_OWNERSHIP_HISTORY_GBDT",
                "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "validation_origin": ctx.validation_origin,
                "selected_winner": sel,
                "winner_config": winner_cfg,
                "outer_mean_ndcg@5": float(outer_df["ndcg@5"].mean()) if not outer_df.empty else None,
                "honest_reporting_applied": True,
            }
        )
        out_p = Path(output_dir)
        atomic_write_csv(out_p / "B01_OWNERSHIP_GBDT_OUTER_RESULTS.csv", outer_df)
        atomic_write_csv(out_p / "B01_OWNERSHIP_GBDT_PAIRED_COMPARISONS.csv", comp_df)
        atomic_write_json(out_p / "B01_OWNERSHIP_GBDT_SUMMARY.json", summary)
        return {"summary": summary, "outer_df": outer_df, "comparisons_df": comp_df}
