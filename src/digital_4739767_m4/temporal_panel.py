"""Corrected three-state temporal panel pipeline (Mission 04C).

Fixes applied over Mission 04:
- M04-04: Continuous monthly calendar (calendar_months) and per-user monthly
  observation mask (observed_months_mask) so zero-acquisition months are never
  dropped and observed zero-acquisition months are distinguished from absent months.
- M04-08 & M04C-NEW-01: Explicit stale-snapshot policy ('strict_exact_only' default
  vs 'carry_forward_stale' sensitivity). In strict mode, AsOfProfileTransformer fits
  exclusively on exact-snapshot users and stale users are not treated as eligible
  observed cutoff states.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .constants import (
    CATEGORICAL_PROFILE_COLS,
    NUMERIC_PROFILE_COLS,
    STATE_ABSENT,
    STATE_NOT_OWNED,
    STATE_OWNED,
    STATE_UNKNOWN,
    TemporalLeakageError,
)


def sha256_ndarray(arr: np.ndarray) -> str:
    """Exact content SHA-256 of a dense NumPy array (shape, dtype, and contiguous raw bytes)."""
    a = np.asarray(arr)
    h = hashlib.sha256()
    h.update(f"ndarray:{a.shape}:{a.dtype.str}:".encode("utf-8"))
    if a.dtype == object:
        for val in a.ravel().tolist():
            if val is None or (isinstance(val, float) and np.isnan(val)):
                h.update(b"\x00<NULL>\x00")
            else:
                enc = f"{type(val).__name__}:{val}".encode("utf-8")
                h.update(len(enc).to_bytes(8, "little"))
                h.update(enc)
    else:
        c = np.ascontiguousarray(a)
        if np.issubdtype(c.dtype, np.floating):
            # Canonicalize -0.0 -> +0.0 and all NaN bit patterns to a single NaN representation
            c = c.copy()
            c[c == 0.0] = 0.0
            nan_mask = np.isnan(c)
            if nan_mask.any():
                c[nan_mask] = np.nan
        h.update(memoryview(c).cast("B"))
    return h.hexdigest()


def sha256_csr(mat: sparse.spmatrix | np.ndarray) -> str:
    """Exact canonical content SHA-256 of a sparse CSR matrix (sorted indices, explicit shape/dtype/buffers)."""
    if not sparse.issparse(mat):
        return sha256_ndarray(np.asarray(mat))
    csr = mat.tocsr()
    if not csr.has_sorted_indices or not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
        csr.sort_indices()
    h = hashlib.sha256()
    h.update(f"csr:{csr.shape}:{csr.data.dtype.str}:{csr.nnz}:".encode("utf-8"))
    h.update(sha256_ndarray(csr.data).encode("ascii"))
    h.update(sha256_ndarray(csr.indices).encode("ascii"))
    h.update(sha256_ndarray(csr.indptr).encode("ascii"))
    return h.hexdigest()


def sha256_dataframe_exact(df: pd.DataFrame) -> str:
    """Exact full-content SHA-256 of a pandas DataFrame (column order, dtypes, and every cell value)."""
    h = hashlib.sha256()
    h.update(f"df:{df.shape}:".encode("utf-8"))
    for col in df.columns:
        ser = df[col]
        h.update(f"|col:{col}:{ser.dtype}:".encode("utf-8"))
        if isinstance(ser.dtype, pd.CategoricalDtype):
            h.update(sha256_ndarray(ser.cat.codes.to_numpy(dtype=np.int64)).encode("ascii"))
            cats_raw = json.dumps([str(x) for x in ser.cat.categories.tolist()], ensure_ascii=False).encode("utf-8")
            h.update(hashlib.sha256(cats_raw).hexdigest().encode("ascii"))
        elif pd.api.types.is_numeric_dtype(ser.dtype) or pd.api.types.is_bool_dtype(ser.dtype):
            arr = ser.to_numpy(dtype=np.float64 if pd.api.types.is_float_dtype(ser.dtype) else None, copy=False)
            if arr.dtype == object:
                # Nullable pandas extension dtype (e.g. Int64/boolean)
                isna = ser.isna().to_numpy(dtype=np.bool_)
                h.update(sha256_ndarray(isna).encode("ascii"))
                vals = ser.astype(object).to_numpy()
                h.update(sha256_ndarray(vals).encode("ascii"))
            else:
                h.update(sha256_ndarray(arr).encode("ascii"))
        elif pd.api.types.is_datetime64_any_dtype(ser.dtype):
            h.update(sha256_ndarray(ser.astype("int64").to_numpy()).encode("ascii"))
        else:
            isna = ser.isna().to_numpy(dtype=np.bool_)
            h.update(sha256_ndarray(isna).encode("ascii"))
            # Fast length-prefixed UTF-8 encoding of all non-null values in exact row order
            vals = ser.to_numpy(dtype=object, copy=False)
            parts = []
            for v, is_m in zip(vals, isna):
                if is_m:
                    parts.append(b"\x00")
                else:
                    b = str(v).encode("utf-8")
                    parts.append(len(b).to_bytes(4, "little") + b)
            h.update(hashlib.sha256(b"".join(parts)).hexdigest().encode("ascii"))
    return h.hexdigest()


def sha256_transformer(transformer: "AsOfProfileTransformer") -> str:
    """Exact SHA-256 of fitted AsOfProfileTransformer state (medians, modes, scaler, OHE categories)."""
    payload: dict[str, Any] = {
        "origin_date": int(transformer.origin_date),
        "numeric_cols": list(transformer.numeric_cols),
        "categorical_cols": list(transformer.categorical_cols),
        "n_fit_users": int(transformer.n_fit_users_),
        "medians": {str(k): float(v) for k, v in sorted(transformer.medians_.items())},
        "modes": {str(k): str(v) for k, v in sorted(transformer.modes_.items())},
        "feature_names": list(transformer.feature_names_),
    }
    if transformer.scaler_ is not None:
        if getattr(transformer.scaler_, "scale_", None) is not None:
            payload["scaler_scale_sha256"] = sha256_ndarray(transformer.scaler_.scale_)
        if getattr(transformer.scaler_, "var_", None) is not None:
            payload["scaler_var_sha256"] = sha256_ndarray(transformer.scaler_.var_)
        if getattr(transformer.scaler_, "mean_", None) is not None:
            payload["scaler_mean_sha256"] = sha256_ndarray(transformer.scaler_.mean_)
    if transformer.encoder_ is not None and getattr(transformer.encoder_, "categories_", None) is not None:
        payload["encoder_categories"] = [[str(x) for x in c.tolist()] for c in transformer.encoder_.categories_]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def month_diff(date_a: int, date_b: int) -> int:
    ya, ma = date_a // 10000, (date_a // 100) % 100
    yb, mb = date_b // 10000, (date_b // 100) % 100
    return (yb - ya) * 12 + (mb - ma)


def add_months_yyyymmdd(date_int: int, delta_months: int) -> int:
    y = date_int // 10000
    m = (date_int // 100) % 100
    d = date_int % 100
    total = (y * 12 + (m - 1)) + delta_months
    ny = total // 12
    nm = (total % 12) + 1
    return ny * 10000 + nm * 100 + d


def continuous_month_calendar(start_date: int, end_date: int) -> tuple[int, ...]:
    """Return every consecutive monthly YYYYMM28 date from start_date to end_date inclusive."""
    span = month_diff(int(start_date), int(end_date))
    if span < 0:
        raise ValueError(f"start_date {start_date} > end_date {end_date}")
    return tuple(add_months_yyyymmdd(int(start_date), k) for k in range(span + 1))


@dataclass(frozen=True)
class TransitionPolicy:
    name: str = "strict_primary"
    allow_multimonth_gap_acquisitions: bool = False
    treat_unknown_as_not_owned: bool = False
    allow_first_observation_as_acquisition: bool = False
    require_known_not_owned_for_candidate: bool = True
    stale_snapshot_policy: Literal["strict_exact_only", "carry_forward_stale"] = "strict_exact_only"

    def __post_init__(self) -> None:
        if self.allow_first_observation_as_acquisition:
            raise ValueError(
                "First observation with owned product must never be counted as an acquisition."
            )
        if self.stale_snapshot_policy not in ("strict_exact_only", "carry_forward_stale"):
            raise ValueError(f"Unsupported stale_snapshot_policy: {self.stale_snapshot_policy}")


STRICT_PRIMARY_POLICY = TransitionPolicy(
    name="strict_primary",
    allow_multimonth_gap_acquisitions=False,
    treat_unknown_as_not_owned=False,
    require_known_not_owned_for_candidate=True,
    stale_snapshot_policy="strict_exact_only",
)

SENSITIVITY_INCLUDE_GAPS_POLICY = TransitionPolicy(
    name="sensitivity_include_multimonth_gaps",
    allow_multimonth_gap_acquisitions=True,
    treat_unknown_as_not_owned=False,
    require_known_not_owned_for_candidate=True,
    stale_snapshot_policy="strict_exact_only",
)

SENSITIVITY_UNKNOWN_AS_ZERO_POLICY = TransitionPolicy(
    name="sensitivity_unknown_as_not_owned",
    allow_multimonth_gap_acquisitions=False,
    treat_unknown_as_not_owned=True,
    require_known_not_owned_for_candidate=False,
    stale_snapshot_policy="strict_exact_only",
)

SENSITIVITY_CARRY_FORWARD_STALE_POLICY = TransitionPolicy(
    name="sensitivity_carry_forward_stale",
    allow_multimonth_gap_acquisitions=False,
    treat_unknown_as_not_owned=False,
    require_known_not_owned_for_candidate=True,
    stale_snapshot_policy="carry_forward_stale",
)


@dataclass
class TransitionSummary:
    certain_acquisitions: int = 0
    certain_closures: int = 0
    certain_reacquisitions: int = 0
    first_observation_owned: int = 0
    first_observation_not_owned: int = 0
    first_observation_unknown: int = 0
    gap_acquisitions: int = 0
    gap_closures: int = 0
    gap_reacquisitions: int = 0
    ambiguous_unknown_to_owned: int = 0
    ambiguous_owned_to_unknown: int = 0
    ambiguous_other: int = 0


@dataclass
class AsOfProfileTransformer:
    """Profile preprocessor fitted exclusively on the authorized as-of population at one origin."""

    origin_date: int
    numeric_cols: tuple[str, ...] = NUMERIC_PROFILE_COLS
    categorical_cols: tuple[str, ...] = CATEGORICAL_PROFILE_COLS
    medians_: dict[str, float] = field(default_factory=dict)
    modes_: dict[str, str] = field(default_factory=dict)
    scaler_: StandardScaler | None = None
    encoder_: OneHotEncoder | None = None
    n_fit_users_: int = 0
    feature_names_: list[str] = field(default_factory=list)

    def fit(self, profiles_df: pd.DataFrame, max_observed_date: int) -> "AsOfProfileTransformer":
        if int(max_observed_date) > int(self.origin_date):
            raise TemporalLeakageError(
                f"Temporal leakage detected: profile max date {max_observed_date} > origin {self.origin_date}"
            )
        if len(profiles_df) == 0:
            raise ValueError("Cannot fit AsOfProfileTransformer on empty profile DataFrame.")
        self.n_fit_users_ = len(profiles_df)
        num_blocks = []
        miss_blocks = []
        self.feature_names_ = []
        for col in self.numeric_cols:
            raw = pd.to_numeric(
                profiles_df[col] if col in profiles_df.columns else pd.Series(np.nan, index=profiles_df.index),
                errors="coerce",
            )
            if col == "seniority_months":
                raw = raw.mask(raw < 0, np.nan)
            med = float(raw.median()) if raw.notna().any() else 0.0
            self.medians_[col] = med
            miss_blocks.append(raw.isna().to_numpy(dtype=np.float64)[:, None])
            num_blocks.append(raw.fillna(med).to_numpy(dtype=np.float64)[:, None])
            self.feature_names_.append(col)
        for col in self.numeric_cols:
            self.feature_names_.append(f"{col}_is_missing")

        num_mat = np.hstack(num_blocks)
        self.scaler_ = StandardScaler(with_mean=False)
        self.scaler_.fit(num_mat)

        cat_frame = pd.DataFrame(index=profiles_df.index)
        for col in self.categorical_cols:
            if col in profiles_df.columns:
                ser = profiles_df[col].astype(object)
                ser = ser.where(ser.notna() & (ser.astype(str).str.strip() != ""), np.nan)
            else:
                ser = pd.Series(np.nan, index=profiles_df.index, dtype=object)
            mode_series = ser.dropna().mode()
            mode_val = str(mode_series.iloc[0]) if len(mode_series) else "__MISSING__"
            self.modes_[col] = mode_val
            cat_frame[col] = ser.fillna("__MISSING__").astype(str)

        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.encoder_.fit(cat_frame)
        self.feature_names_.extend(self.encoder_.get_feature_names_out(list(self.categorical_cols)).tolist())
        return self

    def transform(self, profiles_df: pd.DataFrame) -> sparse.csr_matrix:
        if self.scaler_ is None or self.encoder_ is None:
            raise RuntimeError("Transformer must be fitted before transform().")
        num_blocks = []
        miss_blocks = []
        for col in self.numeric_cols:
            raw = pd.to_numeric(
                profiles_df[col] if col in profiles_df.columns else pd.Series(np.nan, index=profiles_df.index),
                errors="coerce",
            )
            if col == "seniority_months":
                raw = raw.mask(raw < 0, np.nan)
            miss_blocks.append(raw.isna().to_numpy(dtype=np.float64)[:, None])
            num_blocks.append(raw.fillna(self.medians_[col]).to_numpy(dtype=np.float64)[:, None])

        num_scaled = self.scaler_.transform(np.hstack(num_blocks))
        miss_mat = np.hstack(miss_blocks)

        cat_frame = pd.DataFrame(index=profiles_df.index)
        for col in self.categorical_cols:
            if col in profiles_df.columns:
                ser = profiles_df[col].astype(object)
                ser = ser.where(ser.notna() & (ser.astype(str).str.strip() != ""), np.nan)
            else:
                ser = pd.Series(np.nan, index=profiles_df.index, dtype=object)
            cat_frame[col] = ser.fillna("__MISSING__").astype(str)

        cat_ohe = self.encoder_.transform(cat_frame)
        return sparse.hstack(
            [sparse.csr_matrix(num_scaled), sparse.csr_matrix(miss_mat), cat_ohe],
            format="csr",
        ).astype(np.float64)


@dataclass
class AsOfBundle:
    """Strictly leak-free data bundle constructed only from records with date <= origin_date."""

    origin_date: int
    policy: TransitionPolicy
    customer_ids: tuple[str, ...]
    product_ids: tuple[str, ...]
    ownership_state: np.ndarray            # (N, P) int8 in {-2, -1, 0, 1}
    snapshot_dates: np.ndarray             # (N,) int32 last observed date <= origin_date
    exact_snapshot_mask: np.ndarray        # (N,) bool snapshot_dates == origin_date
    eligible_candidates: np.ndarray        # (N, P) bool eligible unowned candidates per policy
    carried_forward_candidates: np.ndarray # (N, P) bool candidates ignoring exact_snapshot_mask (diagnostic)
    profiles: pd.DataFrame                 # aligned 1-to-1 to customer_ids, with profile_date <= origin_date
    profile_missing_mask: np.ndarray       # (N,) bool whether all profile fields missing at snapshot
    interaction_matrix: sparse.csr_matrix  # (N, P) binary acquisitions strictly <= origin_date
    calendar_months: tuple[int, ...]       # Continuous monthly calendar <= origin_date (M04-04)
    observed_months_mask: np.ndarray       # (N, T_cal) bool whether customer u observed in month t (M04-04)
    monthly_acquisition_baskets: dict[int, sparse.csr_matrix]  # date_int -> (N, P) binary CSR for EVERY calendar month
    months_observed_count: np.ndarray      # (N,) int32 number of observed months <= origin_date
    transition_events: pd.DataFrame        # classified transitions <= origin_date
    transition_summary: TransitionSummary
    transformer: AsOfProfileTransformer
    profile_features: sparse.csr_matrix    # (N, D_prof)
    combined_features: sparse.csr_matrix   # (N, D_prof + P)
    provenance: dict
    _cid_np_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _hprr_static_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _content_fingerprints_cache: dict[str, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def content_fingerprints(self) -> dict[str, str]:
        """Compute once and memoize complete SHA-256 content identities for all bundle components (OPT-A01)."""
        if self._content_fingerprints_cache is None:
            product_ids_sha = hashlib.sha256(
                json.dumps(list(self.product_ids), ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            policy_sha = hashlib.sha256(
                json.dumps(asdict(self.policy), sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            inter_sha = sha256_csr(self.interaction_matrix)
            prof_feat_sha = sha256_csr(self.profile_features)
            comb_feat_sha = sha256_csr(self.combined_features)
            profiles_sha = sha256_dataframe_exact(self.profiles)
            own_sha = sha256_ndarray(self.ownership_state)
            elig_sha = sha256_ndarray(self.eligible_candidates)
            snap_sha = sha256_ndarray(self.snapshot_dates)
            trans_sha = sha256_transformer(self.transformer)
            src_digest = str(self.provenance.get("source_data_digest", ""))
            fps: dict[str, str] = {
                "origin_date": str(int(self.origin_date)),
                "user_registry_sha256": str(self.provenance.get("user_registry_sha256", "")),
                "product_ids_sha256": product_ids_sha,
                "policy_sha256": policy_sha,
                "interaction_matrix_sha256": inter_sha,
                "profile_features_sha256": prof_feat_sha,
                "combined_features_sha256": comb_feat_sha,
                "profiles_sha256": profiles_sha,
                "ownership_state_sha256": own_sha,
                "eligible_candidates_sha256": elig_sha,
                "snapshot_dates_sha256": snap_sha,
                "transformer_sha256": trans_sha,
                "source_data_digest": src_digest,
            }
            fps["bundle_content_sha256"] = hashlib.sha256(
                json.dumps(fps, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            self._content_fingerprints_cache = fps
        return self._content_fingerprints_cache

    def cached_hprr_static_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cached (prod_pop, user_train_cnt, age_col, sen_col) avoiding repeated O(N) pandas parses."""
        if self._hprr_static_cache is None:
            pop_raw = np.asarray(self.interaction_matrix.sum(axis=0)).ravel().astype(np.float64)
            prod_pop = pop_raw / max(1.0, float(pop_raw.max()))
            user_train_cnt = np.asarray(self.interaction_matrix.sum(axis=1)).ravel().astype(np.float64)
            age_col = pd.to_numeric(
                self.profiles.get("age", pd.Series(np.nan, index=self.profiles.index)), errors="coerce"
            ).to_numpy(dtype=np.float64)
            sen_col = pd.to_numeric(
                self.profiles.get("seniority_months", pd.Series(np.nan, index=self.profiles.index)), errors="coerce"
            ).to_numpy(dtype=np.float64)
            sen_col = np.where(sen_col < 0, np.nan, sen_col)
            self._hprr_static_cache = (prod_pop, user_train_cnt, age_col, sen_col)
        return self._hprr_static_cache

    def assert_no_future_leakage(self) -> None:
        if len(self.snapshot_dates) and int(self.snapshot_dates.max()) > self.origin_date:
            raise TemporalLeakageError("Snapshot date exceeds origin_date.")
        if self.calendar_months and max(self.calendar_months) > self.origin_date:
            raise TemporalLeakageError("Calendar month exceeds origin_date.")
        if not self.profiles.empty:
            if "profile_date" in self.profiles.columns:
                p_dates = self.profiles["profile_date"].to_numpy()
                if len(p_dates):
                    try:
                        max_pd = int(np.nanmax(p_dates))
                        if max_pd > self.origin_date:
                            raise TemporalLeakageError("Profile date exceeds origin_date.")
                    except (TypeError, ValueError):
                        valid_dates = self.profiles["profile_date"].dropna()
                        if len(valid_dates) and int(valid_dates.max()) > self.origin_date:
                            raise TemporalLeakageError("Profile date exceeds origin_date.")
            if "customer_id" in self.profiles.columns:
                if self._cid_np_cache is None or len(self._cid_np_cache) != len(self.customer_ids):
                    self._cid_np_cache = np.asarray(self.customer_ids, dtype=object)
                col_arr = self.profiles["customer_id"].to_numpy()
                if len(col_arr) != len(self._cid_np_cache):
                    raise ValueError("profiles DataFrame customer_id order does not match bundle.customer_ids.")
                if not np.array_equal(col_arr, self._cid_np_cache):
                    if tuple(self.profiles["customer_id"].astype(str).tolist()) != self.customer_ids:
                        raise ValueError("profiles DataFrame customer_id order does not match bundle.customer_ids.")
        if not self.transition_events.empty:
            if int(self.transition_events["date_int"].max()) > self.origin_date:
                raise TemporalLeakageError("Transition event exceeds origin_date.")
        if self.monthly_acquisition_baskets:
            if max(self.monthly_acquisition_baskets.keys()) > self.origin_date:
                raise TemporalLeakageError("Monthly acquisition basket exceeds origin_date.")


@dataclass
class HorizonOutcomes:
    """Future outcomes evaluated strictly on (origin_date, origin_date + horizon_months]."""

    origin_date: int
    horizon_months: int
    horizon_dates: tuple[int, ...]
    policy: TransitionPolicy
    followup_months_observed: np.ndarray   # (N,) int32 in [0, horizon_months]
    complete_followup_mask: np.ndarray     # (N,) bool == horizon_months (observation count only)
    horizon_unknown_mask: np.ndarray       # (N,) bool any unknown ownership cell during horizon
    origin_unknown_mask: np.ndarray        # (N,) bool any unknown ownership cell at origin
    censored_mask: np.ndarray              # (N,) bool (~complete_followup) | horizon_unknown | origin_unknown | stale_origin
    uncensored_mask: np.ndarray            # (N,) bool exact complement ~censored_mask
    raw_acquisitions: np.ndarray           # (N, P) bool acquisitions in horizon per policy
    corrected_targets: np.ndarray          # (N, P) bool raw_acquisitions & eligible_candidates
    reacquisitions_in_horizon: np.ndarray  # (N, P) bool
    gap_acquisitions_in_horizon: np.ndarray  # (N, P) bool
    ambiguous_in_horizon: np.ndarray       # (N, P) bool


def classify_panel_transitions(
    panel_df: pd.DataFrame,
    product_ids: tuple[str, ...],
    max_date: int | None = None,
) -> tuple[pd.DataFrame, TransitionSummary]:
    df = panel_df.copy()
    if max_date is not None:
        df = df.loc[df["date_int"] <= int(max_date)].copy()
    if df.empty:
        empty = pd.DataFrame(
            columns=[
                "customer_id",
                "date_int",
                "prev_date_int",
                "month_gap",
                "product_idx",
                "product_id",
                "transition_type",
            ]
        )
        return empty, TransitionSummary()

    df["customer_id"] = df["customer_id"].astype(str)
    df["date_int"] = df["date_int"].astype(int)
    if df.duplicated(["customer_id", "date_int"]).any():
        raise ValueError("Duplicate (customer_id, date_int) rows detected in temporal panel.")
    df = df.sort_values(["customer_id", "date_int"], kind="mergesort").reset_index(drop=True)

    p = len(product_ids)
    prod_raw = df[list(product_ids)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    unk = np.isnan(prod_raw)
    non_unk = prod_raw[~unk]
    if len(non_unk) and not np.all((non_unk == 0.0) | (non_unk == 1.0)):
        raise ValueError("Ownership matrix contains values outside {0, 1, NaN}.")
    states = np.where(unk, STATE_UNKNOWN, np.nan_to_num(prod_raw, nan=0.0)).astype(np.int8)

    cids = df["customer_id"].to_numpy()
    dates = df["date_int"].to_numpy(dtype=np.int32)
    n_rows = len(df)

    summary = TransitionSummary()
    same_cust = np.zeros(n_rows, dtype=bool)
    if n_rows > 1:
        same_cust[1:] = cids[1:] == cids[:-1]
    first_mask = ~same_cust

    first_states = states[first_mask]
    summary.first_observation_owned = int(np.sum(first_states == STATE_OWNED))
    summary.first_observation_not_owned = int(np.sum(first_states == STATE_NOT_OWNED))
    summary.first_observation_unknown = int(np.sum(first_states == STATE_UNKNOWN))

    if not same_cust.any():
        empty = pd.DataFrame(
            columns=[
                "customer_id",
                "date_int",
                "prev_date_int",
                "month_gap",
                "product_idx",
                "product_id",
                "transition_type",
            ]
        )
        return empty, summary

    t_idx = np.flatnonzero(same_cust)
    d0 = dates[t_idx - 1].astype(np.int64)
    d1 = dates[t_idx].astype(np.int64)
    gaps = ((d1 // 10000) - (d0 // 10000)) * 12 + (((d1 // 100) % 100) - ((d0 // 100) % 100))
    if np.any(gaps <= 0):
        bad_pos = int(np.flatnonzero(gaps <= 0)[0])
        raise ValueError(f"Non-increasing month dates for customer: {int(d0[bad_pos])} -> {int(d1[bad_pos])}")

    is_consec = (gaps == 1)[:, None]
    s0 = states[t_idx - 1]
    s1 = states[t_idx]

    # Exact per-customer cumulative ever_owned strictly before each row t_idx
    owned_int = (states == STATE_OWNED).astype(np.int32)
    csum = np.cumsum(owned_int, axis=0)
    start_idx = np.maximum.accumulate(np.where(first_mask, np.arange(n_rows, dtype=np.int64), 0))
    cust_start = start_idx[t_idx]
    base_csum = np.where(cust_start[:, None] > 0, csum[np.maximum(cust_start - 1, 0)], 0)
    ever_owned_before = (csum[t_idx - 1] - base_csum) > 0

    m_not0_own1 = (s0 == STATE_NOT_OWNED) & (s1 == STATE_OWNED)
    m_own0_not1 = (s0 == STATE_OWNED) & (s1 == STATE_NOT_OWNED)
    m_unk0_own1 = (s0 == STATE_UNKNOWN) & (s1 == STATE_OWNED)
    m_own0_unk1 = (s0 == STATE_OWNED) & (s1 == STATE_UNKNOWN)

    c_acq = is_consec & m_not0_own1 & (~ever_owned_before)
    c_reacq = is_consec & m_not0_own1 & ever_owned_before
    c_close = is_consec & m_own0_not1
    c_u2o = is_consec & m_unk0_own1
    c_o2u = is_consec & m_own0_unk1

    g_acq = (~is_consec) & m_not0_own1 & (~ever_owned_before)
    g_reacq = (~is_consec) & m_not0_own1 & ever_owned_before
    g_close = (~is_consec) & m_own0_not1
    g_u2o = (~is_consec) & m_unk0_own1
    g_o2u = (~is_consec) & m_own0_unk1

    code = np.zeros(s0.shape, dtype=np.int8)
    code[c_acq] = 1
    code[c_reacq] = 2
    code[c_close] = 3
    code[c_u2o] = 4
    code[c_o2u] = 5
    code[g_acq] = 6
    code[g_reacq] = 7
    code[g_close] = 8
    code[g_u2o] = 9
    code[g_o2u] = 10

    active = (s0 != s1) | (s0 == STATE_UNKNOWN)
    amb_other = active & (code == 0) & ((s0 == STATE_UNKNOWN) | (s1 == STATE_UNKNOWN))

    n_c_reacq = int(c_reacq.sum())
    n_g_reacq = int(g_reacq.sum())
    summary.certain_acquisitions = int(c_acq.sum()) + n_c_reacq
    summary.certain_reacquisitions = n_c_reacq
    summary.certain_closures = int(c_close.sum())
    summary.gap_acquisitions = int(g_acq.sum()) + n_g_reacq
    summary.gap_reacquisitions = n_g_reacq
    summary.gap_closures = int(g_close.sum())
    summary.ambiguous_unknown_to_owned = int(c_u2o.sum()) + int(g_u2o.sum())
    summary.ambiguous_owned_to_unknown = int(c_o2u.sum()) + int(g_o2u.sum())
    summary.ambiguous_other = int(amb_other.sum())

    ev_r, ev_j = np.nonzero(code > 0)
    if len(ev_r) == 0:
        empty = pd.DataFrame(
            columns=[
                "customer_id",
                "date_int",
                "prev_date_int",
                "month_gap",
                "product_idx",
                "product_id",
                "transition_type",
            ]
        )
        return empty, summary

    type_names = np.array(
        [
            "",
            "certain_acquisition",
            "certain_reacquisition",
            "certain_closure",
            "ambiguous_unknown_to_owned",
            "ambiguous_owned_to_unknown",
            "gap_acquisition",
            "gap_reacquisition",
            "gap_closure",
            "gap_ambiguous_unknown_to_owned",
            "gap_ambiguous_owned_to_unknown",
        ],
        dtype=object,
    )
    prod_arr = np.asarray(product_ids, dtype=object)
    row_positions = t_idx[ev_r]
    ev_df = pd.DataFrame(
        {
            "customer_id": cids[row_positions],
            "date_int": d1[ev_r].astype(np.int64),
            "prev_date_int": d0[ev_r].astype(np.int64),
            "month_gap": gaps[ev_r].astype(np.int64),
            "product_idx": ev_j.astype(np.int64),
            "product_id": prod_arr[ev_j],
            "transition_type": type_names[code[ev_r, ev_j]],
        }
    )
    return ev_df, summary


def _accepted_acquisition_types(policy: TransitionPolicy) -> set[str]:
    types = {"certain_acquisition", "certain_reacquisition"}
    if policy.allow_multimonth_gap_acquisitions:
        types.update({"gap_acquisition", "gap_reacquisition"})
    if policy.treat_unknown_as_not_owned:
        types.add("ambiguous_unknown_to_owned")
        if policy.allow_multimonth_gap_acquisitions:
            types.add("gap_ambiguous_unknown_to_owned")
    return types


def build_as_of_bundle(
    panel_df: pd.DataFrame,
    origin_date: int,
    product_ids: tuple[str, ...],
    policy: TransitionPolicy = STRICT_PRIMARY_POLICY,
    lookback_months: int | None = None,
) -> AsOfBundle:
    """Construct a strictly leak-free bundle from records with date_int <= origin_date."""
    origin_date = int(origin_date)
    as_of_df = panel_df.loc[panel_df["date_int"] <= origin_date].copy()
    if as_of_df.empty:
        raise ValueError(f"No panel records available on or before origin_date={origin_date}")

    as_of_df["customer_id"] = as_of_df["customer_id"].astype(str)
    as_of_df["date_int"] = as_of_df["date_int"].astype(int)
    as_of_df = as_of_df.sort_values(["customer_id", "date_int"], kind="mergesort").reset_index(drop=True)

    customer_ids = tuple(sorted(as_of_df["customer_id"].unique().tolist()))
    uid_map = {cid: i for i, cid in enumerate(customer_ids)}
    n_users = len(customer_ids)
    n_items = len(product_ids)

    # Continuous monthly calendar from first observed month up to origin_date (M04-04)
    first_panel_date = int(as_of_df["date_int"].min())
    cal_months = continuous_month_calendar(first_panel_date, origin_date)
    cal_to_idx = {d: i for i, d in enumerate(cal_months)}

    observed_months_mask = np.zeros((n_users, len(cal_months)), dtype=bool)
    u_obs = as_of_df["customer_id"].map(uid_map).to_numpy(dtype=np.int64)
    t_obs = as_of_df["date_int"].map(cal_to_idx).to_numpy(dtype=np.int64)
    observed_months_mask[u_obs, t_obs] = True

    latest_rows = as_of_df.groupby("customer_id", sort=True).tail(1).copy()
    latest_rows = latest_rows.set_index("customer_id").loc[list(customer_ids)].reset_index()

    snapshot_dates = latest_rows["date_int"].to_numpy(dtype=np.int32)
    exact_snapshot_mask = snapshot_dates == origin_date

    prod_raw = latest_rows[list(product_ids)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ownership_state = np.where(np.isnan(prod_raw), STATE_UNKNOWN, np.nan_to_num(prod_raw, nan=0.0)).astype(np.int8)

    if policy.require_known_not_owned_for_candidate:
        carried_candidates = ownership_state == STATE_NOT_OWNED
    elif policy.treat_unknown_as_not_owned:
        carried_candidates = (ownership_state == STATE_NOT_OWNED) | (ownership_state == STATE_UNKNOWN)
    else:
        carried_candidates = ownership_state == STATE_NOT_OWNED

    # M04-08 & M04C-NEW-01: under strict_exact_only, stale snapshots are not eligible observed states
    if policy.stale_snapshot_policy == "strict_exact_only":
        eligible_candidates = carried_candidates & exact_snapshot_mask[:, None]
    else:
        eligible_candidates = carried_candidates.copy()

    profile_cols_present = [c for c in (*NUMERIC_PROFILE_COLS, *CATEGORICAL_PROFILE_COLS) if c in latest_rows.columns]
    profiles = latest_rows[["customer_id", *profile_cols_present]].copy()
    profiles["profile_date"] = snapshot_dates
    if profile_cols_present:
        profile_missing_mask = profiles[profile_cols_present].isna().all(axis=1).to_numpy(dtype=bool)
    else:
        profile_missing_mask = np.ones(n_users, dtype=bool)

    months_observed_count = observed_months_mask.sum(axis=1).astype(np.int32)

    transitions_df, trans_summary = classify_panel_transitions(as_of_df, product_ids, max_date=origin_date)
    accepted_types = _accepted_acquisition_types(policy)
    acq_df = transitions_df.loc[transitions_df["transition_type"].isin(accepted_types)].copy()

    if lookback_months is not None and not acq_df.empty:
        min_date = add_months_yyyymmdd(origin_date, -(int(lookback_months) - 1))
        acq_df = acq_df.loc[acq_df["date_int"] >= min_date].copy()

    # Populate EVERY calendar month with an explicit CSR matrix (zero matrix if zero acquisitions)
    baskets: dict[int, sparse.csr_matrix] = {
        d_int: sparse.csr_matrix((n_users, n_items), dtype=np.float32) for d_int in cal_months
    }
    if acq_df.empty:
        inter_mat = sparse.csr_matrix((n_users, n_items), dtype=np.float32)
    else:
        u_idx = acq_df["customer_id"].map(uid_map).to_numpy(dtype=np.int32)
        i_idx = acq_df["product_idx"].to_numpy(dtype=np.int32)
        inter_mat = sparse.csr_matrix(
            (np.ones(len(u_idx), dtype=np.float32), (u_idx, i_idx)),
            shape=(n_users, n_items),
        )
        inter_mat.data[:] = 1.0
        for d_val, grp in acq_df.groupby("date_int", sort=True):
            gu = grp["customer_id"].map(uid_map).to_numpy(dtype=np.int32)
            gi = grp["product_idx"].to_numpy(dtype=np.int32)
            mat = sparse.csr_matrix(
                (np.ones(len(gu), dtype=np.float32), (gu, gi)),
                shape=(n_users, n_items),
            )
            mat.data[:] = 1.0
            baskets[int(d_val)] = mat

    # M04C-NEW-01: under strict_exact_only, fit transformer strictly on exact-cutoff users if any exist
    if policy.stale_snapshot_policy == "strict_exact_only" and exact_snapshot_mask.any():
        fit_profiles = profiles.loc[exact_snapshot_mask]
    else:
        fit_profiles = profiles
    max_obs_date = int(as_of_df["date_int"].max())
    transformer = AsOfProfileTransformer(origin_date=origin_date).fit(fit_profiles, max_observed_date=max_obs_date)
    profile_features = transformer.transform(profiles)
    combined_features = sparse.hstack([profile_features, inter_mat.astype(np.float64)], format="csr")

    registry_sha = hashlib.sha256("\n".join(customer_ids).encode("utf-8")).hexdigest()
    provenance = {
        "origin_date": origin_date,
        "max_source_date_used": max_obs_date,
        "policy": policy.name,
        "stale_snapshot_policy": policy.stale_snapshot_policy,
        "lookback_months": lookback_months,
        "n_users_as_of": n_users,
        "n_exact_cutoff_snapshot_users": int(exact_snapshot_mask.sum()),
        "n_stale_snapshot_users": int((~exact_snapshot_mask).sum()),
        "transformer_fit_users": transformer.n_fit_users_,
        "n_calendar_months": len(cal_months),
        "n_products": n_items,
        "user_registry_sha256": registry_sha,
        "future_rows_excluded": True,
    }

    bundle = AsOfBundle(
        origin_date=origin_date,
        policy=policy,
        customer_ids=customer_ids,
        product_ids=product_ids,
        ownership_state=ownership_state,
        snapshot_dates=snapshot_dates,
        exact_snapshot_mask=exact_snapshot_mask,
        eligible_candidates=eligible_candidates,
        carried_forward_candidates=carried_candidates,
        profiles=profiles,
        profile_missing_mask=profile_missing_mask,
        interaction_matrix=inter_mat,
        calendar_months=cal_months,
        observed_months_mask=observed_months_mask,
        monthly_acquisition_baskets=baskets,
        months_observed_count=months_observed_count,
        transition_events=transitions_df,
        transition_summary=trans_summary,
        transformer=transformer,
        profile_features=profile_features,
        combined_features=combined_features,
        provenance=provenance,
    )
    bundle.assert_no_future_leakage()
    return bundle


def extract_horizon_outcomes(
    panel_df: pd.DataFrame,
    bundle: AsOfBundle,
    horizon_months: int = 4,
    policy: TransitionPolicy | None = None,
) -> HorizonOutcomes:
    """Extract observed horizon outcomes (origin_date, origin_date + horizon_months] for bundle users."""
    pol = policy or bundle.policy
    origin = bundle.origin_date
    horizon_dates = tuple(add_months_yyyymmdd(origin, k) for k in range(1, horizon_months + 1))
    horizon_end = horizon_dates[-1]
    horizon_set = set(horizon_dates)

    n_users = len(bundle.customer_ids)
    n_items = len(bundle.product_ids)
    uid_map = {cid: i for i, cid in enumerate(bundle.customer_ids)}

    sub = panel_df.loc[
        (panel_df["date_int"] <= horizon_end)
        & (panel_df["customer_id"].astype(str).isin(uid_map))
    ].copy()
    sub["customer_id"] = sub["customer_id"].astype(str)
    sub["date_int"] = sub["date_int"].astype(int)

    h_rows = sub.loc[sub["date_int"].isin(horizon_set)]
    followup_counts = np.zeros(n_users, dtype=np.int32)
    horizon_has_unknown = np.zeros(n_users, dtype=bool)
    if not h_rows.empty:
        h_u = h_rows["customer_id"].map(uid_map).to_numpy(dtype=np.int64)
        # Since (customer_id, date_int) pairs are unique in panel, count of horizon rows per user == nunique dates
        pair_dedup = h_rows[["customer_id", "date_int"]].drop_duplicates()
        u_dedup = pair_dedup["customer_id"].map(uid_map).to_numpy(dtype=np.int64)
        followup_counts = np.bincount(u_dedup, minlength=n_users).astype(np.int32)
        prod_h = h_rows[list(bundle.product_ids)].apply(pd.to_numeric, errors="coerce").isna().any(axis=1).to_numpy()
        if prod_h.any():
            horizon_has_unknown[h_u[prod_h]] = True

    complete_followup = followup_counts == horizon_months
    origin_has_unknown = (bundle.ownership_state == STATE_UNKNOWN).any(axis=1)
    stale_origin = (~bundle.exact_snapshot_mask) if pol.stale_snapshot_policy == "strict_exact_only" else np.zeros(n_users, dtype=bool)
    censored = (~complete_followup) | horizon_has_unknown | origin_has_unknown | stale_origin
    uncensored = ~censored

    trans_all, _ = classify_panel_transitions(sub, bundle.product_ids, max_date=horizon_end)
    trans_h = trans_all.loc[trans_all["date_int"].isin(horizon_set)]

    raw_acq = np.zeros((n_users, n_items), dtype=bool)
    reacq = np.zeros((n_users, n_items), dtype=bool)
    gap_acq = np.zeros((n_users, n_items), dtype=bool)
    amb = np.zeros((n_users, n_items), dtype=bool)

    if not trans_h.empty:
        accepted = _accepted_acquisition_types(pol)
        tu = trans_h["customer_id"].map(uid_map).to_numpy(dtype=np.int64)
        tj = trans_h["product_idx"].to_numpy(dtype=np.int64)
        tt_ser = trans_h["transition_type"]

        m_acc = tt_ser.isin(accepted).to_numpy()
        if m_acc.any():
            raw_acq[tu[m_acc], tj[m_acc]] = True
        m_reacq = tt_ser.isin({"certain_reacquisition", "gap_reacquisition"}).to_numpy()
        if m_reacq.any():
            reacq[tu[m_reacq], tj[m_reacq]] = True
        m_gap = tt_ser.isin({"gap_acquisition", "gap_reacquisition"}).to_numpy()
        if m_gap.any():
            gap_acq[tu[m_gap], tj[m_gap]] = True
        m_amb = tt_ser.astype(str).str.contains("ambiguous", regex=False).to_numpy()
        if m_amb.any():
            amb[tu[m_amb], tj[m_amb]] = True

    corrected_targets = raw_acq & bundle.eligible_candidates

    return HorizonOutcomes(
        origin_date=origin,
        horizon_months=horizon_months,
        horizon_dates=horizon_dates,
        policy=pol,
        followup_months_observed=followup_counts,
        complete_followup_mask=complete_followup,
        horizon_unknown_mask=horizon_has_unknown,
        origin_unknown_mask=origin_has_unknown,
        censored_mask=censored,
        uncensored_mask=uncensored,
        raw_acquisitions=raw_acq,
        corrected_targets=corrected_targets,
        reacquisitions_in_horizon=reacq,
        gap_acquisitions_in_horizon=gap_acq,
        ambiguous_in_horizon=amb,
    )
