"""Revised baselines, HPRR variants, GBDT, and masked calendar GRU (Mission 04C).

Fixes applied over Mission 04:
- M04-01: Mandatory pre-fit temporal maturity check (validate_supervised_inputs)
  across HPRR, Logistic-only, GradientBoosting, and SequentialGRU.
- M04-02: Zero silent fallbacks; raises NotTrainableError when supervised data
  are absent or single-class in 'full' or 'logistic_only' modes.
- M04-04 & Option C: Continuous monthly calendar GRU sequences with explicit
  observation masks and padding masks; masked GRU hidden-state recurrence
  (both PyTorch nn.GRU for ENSET and exact analytical-BPTT NumPy reference GRU
  for local macOS training verification without PyTorch).
- M04-07: Multi-origin supervised training with per-origin as-of auxiliary fits
  and globally unique row_id feature-label assembly.
- M04-09: Full wiring of als_solver_mode, als_alpha, als_regularization,
  neighbor_dtype, min_cluster_users, shrinkage, and XGBoost/LightGBM GPU options.
- M04-12: Content-addressed AuxiliaryModelCache keyed by origin/registry/params.
- M04C-NEW-02: Safe median fallback from bundle.transformer.medians_ and strict
  profile alignment checks.
- M04C-NEW-04: Validated ablation factory mapping all 16 HYPERPARAMETER_SEARCH_PLAN
  IDs to exact HPRRConfig parameters.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import __version__ as PACKAGE_VERSION
from .constants import (
    FORBIDDEN_POLICY_FEATURES,
    NotTrainableError,
    TemporalLeakageError,
)
from .negative_sampling import (
    join_features_and_labels_by_row_id,
    supervised_pair_hash,
    validate_supervised_inputs,
)
from .neighbors_blocked import (
    BlockedNeighborConfig,
    NormalizedReferenceIndex,
    auto_tune_neighbor_blocks,
    blocked_cosine_neighbors,
    propensity_from_neighbors,
)
from .persistent_cache import PersistentScientificCache
from .telemetry import ProgressTelemetryTracker
from .temporal_panel import AsOfBundle, HorizonOutcomes, month_diff


BASE_RELEVANCE_FEATURES: tuple[str, ...] = (
    "cluster_item_cf_score",
    "als_score",
    "segment_popularity_score",
    "demographic_neighbor_propensity_score",
    "product_popularity",
    "customer_training_product_count",
    "age",
    "seniority_months",
)

USER_CONSTANT_FEATURES: tuple[str, ...] = (
    "customer_training_product_count",
    "age",
    "seniority_months",
)

INTERACTION_FEATURE_PAIRS: tuple[tuple[str, str], ...] = (
    ("age", "product_popularity"),
    ("age", "als_score"),
    ("seniority_months", "product_popularity"),
    ("seniority_months", "cluster_item_cf_score"),
    ("customer_training_product_count", "product_popularity"),
    ("customer_training_product_count", "als_score"),
)

# Verified 1-to-1 mapping from HYPERPARAMETER_SEARCH_PLAN ablation IDs (M04C-NEW-04)
HPRR_ABLATION_SPECS: dict[str, dict] = {
    "logistic_only": {"mode": "logistic_only", "auxiliary_weight": 0.0},
    "auxiliary_only": {"mode": "auxiliary_only"},
    "full": {"mode": "full"},
    "drop_customer_training_product_count": {"drop_features": ("customer_training_product_count",)},
    "drop_age": {"drop_features": ("age",)},
    "drop_seniority_months": {"drop_features": ("seniority_months",)},
    "drop_all_three_user_constant_features": {
        "drop_features": ("customer_training_product_count", "age", "seniority_months")
    },
    "drop_cluster_item_cf": {"drop_features": ("cluster_item_cf_score",)},
    "drop_als": {"drop_features": ("als_score",)},
    "drop_segment_popularity": {"drop_features": ("segment_popularity_score",)},
    "drop_demographic_propensity": {"drop_features": ("demographic_neighbor_propensity_score",)},
    "drop_product_popularity": {"drop_features": ("product_popularity",)},
    "demographic_profile_only": {"demographic_feature_source": "profile_only"},
    "hprr_standardized_logistic": {"standardize_features": True},
    "hprr_user_product_interactions": {"include_user_product_interactions": True},
    "hprr_standardized_with_interactions": {
        "standardize_features": True,
        "include_user_product_interactions": True,
    },
}


class FeatureBatchInterruptedError(RuntimeError):
    """Raised during controlled HPRR feature batch interruption tests (Phase E)."""


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(arr)
    out = np.zeros_like(arr, dtype=np.float64)
    if not finite.any():
        return out
    valid = arr[finite]
    mn, mx = float(valid.min()), float(valid.max())
    if mx - mn < 1e-12:
        out[finite] = 0.0
    else:
        out[finite] = (valid - mn) / (mx - mn)
    out[~finite] = -np.inf
    return out


def normalize_scores_batch(scores_2d: np.ndarray) -> np.ndarray:
    """Exact row-wise vectorized equivalent of normalize_scores() (Phase C)."""
    arr = np.asarray(scores_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D score matrix, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty_like(arr, dtype=np.float64)
    finite = np.isfinite(arr)
    any_fin = finite.any(axis=1)
    out = np.zeros_like(arr, dtype=np.float64)
    if not any_fin.any():
        return out
    safe_min = np.where(finite, arr, np.inf).min(axis=1)
    safe_max = np.where(finite, arr, -np.inf).max(axis=1)
    span = safe_max - safe_min
    good_span = any_fin & (span >= 1e-12)
    if good_span.any():
        g_idx = np.flatnonzero(good_span)
        out[g_idx] = (arr[g_idx] - safe_min[g_idx, None]) / span[g_idx, None]
    # Preserve exact -np.inf on non-finite entries for rows that have at least one finite entry
    non_fin_in_valid = (~finite) & any_fin[:, None]
    if non_fin_in_valid.any():
        out[non_fin_in_valid] = -np.inf
    return out


def _weighted_interaction_matrix(
    bundle: AsOfBundle,
    lookback_months: int | Literal["all"] = "all",
    time_decay_half_life_months: float | None = None,
) -> sparse.csr_matrix:
    n_users, n_items = bundle.interaction_matrix.shape
    if not bundle.monthly_acquisition_baskets:
        return sparse.csr_matrix((n_users, n_items), dtype=np.float32)

    acc = sparse.csr_matrix((n_users, n_items), dtype=np.float64)
    for d_int, mat in sorted(bundle.monthly_acquisition_baskets.items()):
        age_m = month_diff(d_int, bundle.origin_date)
        if age_m < 0:
            raise TemporalLeakageError("Basket date exceeds bundle.origin_date.")
        if lookback_months != "all" and age_m >= int(lookback_months):
            continue
        if mat.nnz == 0:
            continue
        weight = float(0.5 ** (age_m / float(time_decay_half_life_months))) if time_decay_half_life_months is not None else 1.0
        acc = acc + mat.astype(np.float64) * weight
    if time_decay_half_life_months is None:
        acc.data[:] = np.minimum(acc.data, 1.0)
    return acc.tocsr().astype(np.float32)


def fit_as_of_clusters(
    bundle: AsOfBundle,
    n_clusters: int = 5,
    random_state: int = 42,
    use_profile_only: bool = False,
) -> tuple[np.ndarray, MiniBatchKMeans]:
    """Fit MiniBatchKMeans strictly on authorized as-of features (exact-snapshot users in strict mode)."""
    bundle.assert_no_future_leakage()
    feats = bundle.profile_features if use_profile_only else bundle.combined_features
    fit_mask = (
        bundle.exact_snapshot_mask
        if (bundle.policy.stale_snapshot_policy == "strict_exact_only" and bundle.exact_snapshot_mask.any())
        else np.ones(feats.shape[0], dtype=bool)
    )
    fit_feats = feats[fit_mask]
    k = max(1, min(int(n_clusters), fit_feats.shape[0]))
    km = MiniBatchKMeans(
        n_clusters=k,
        batch_size=min(4096, max(16, fit_feats.shape[0])),
        n_init=3,
        max_iter=100,
        random_state=int(random_state),
    )
    km.fit(fit_feats)
    labels = km.predict(feats)
    return labels.astype(np.int32), km


class GlobalPopularityModel:
    name = "global_popularity"

    def __init__(
        self,
        lookback_months: int | Literal["all"] = "all",
        time_decay_half_life_months: float | None = None,
    ):
        self.lookback_months = lookback_months
        self.time_decay_half_life_months = time_decay_half_life_months

    def fit(self, bundle: AsOfBundle) -> "GlobalPopularityModel":
        bundle.assert_no_future_leakage()
        mat = _weighted_interaction_matrix(bundle, self.lookback_months, self.time_decay_half_life_months)
        counts = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
        self.scores_ = counts / max(1.0, float(counts.max()))
        return self

    def score_user(self, user_idx: int) -> np.ndarray:
        return self.scores_.copy()

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        return np.tile(self.scores_, (len(user_indices), 1))


class SegmentPopularityModel:
    name = "segment_popularity"

    def __init__(
        self,
        clusters: int = 5,
        lookback_months: int | Literal["all"] = "all",
        time_decay_half_life_months: float | None = None,
        random_state: int = 42,
    ):
        self.clusters = int(clusters)
        self.lookback_months = lookback_months
        self.time_decay_half_life_months = time_decay_half_life_months
        self.random_state = int(random_state)

    def fit(self, bundle: AsOfBundle, labels: np.ndarray | None = None) -> "SegmentPopularityModel":
        bundle.assert_no_future_leakage()
        if labels is None:
            labels, _ = fit_as_of_clusters(bundle, self.clusters, self.random_state)
        self.labels_ = np.asarray(labels, dtype=np.int32)
        mat = _weighted_interaction_matrix(bundle, self.lookback_months, self.time_decay_half_life_months)
        global_counts = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
        self.global_scores_ = global_counts / max(1.0, float(global_counts.max()))
        self.segment_scores_: dict[int, np.ndarray] = {}
        for lab in np.unique(self.labels_):
            if int(lab) < 0:
                continue
            idx = np.flatnonzero(self.labels_ == lab)
            if len(idx) == 0:
                continue
            counts = np.asarray(mat[idx].sum(axis=0)).ravel().astype(np.float64)
            self.segment_scores_[int(lab)] = counts / max(1.0, float(counts.max()))
        max_lab = max(self.segment_scores_.keys(), default=-1)
        self._score_table_ = np.tile(self.global_scores_, (max(0, max_lab + 1), 1))
        for lab, vec in self.segment_scores_.items():
            if lab >= 0:
                self._score_table_[lab] = vec
        return self

    def score_user(self, user_idx: int) -> np.ndarray:
        lab = int(self.labels_[user_idx]) if 0 <= user_idx < len(self.labels_) else -1
        return self.segment_scores_.get(lab, self.global_scores_).copy()

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64)
        if len(u_arr) == 0:
            return np.empty((0, len(self.global_scores_)), dtype=np.float64)
        n_lab = len(self.labels_)
        in_bounds = (u_arr >= 0) & (u_arr < n_lab)
        labs = np.full(len(u_arr), -1, dtype=np.int32)
        if in_bounds.any():
            labs[in_bounds] = self.labels_[u_arr[in_bounds]]
        table = getattr(self, "_score_table_", None)
        if table is None:
            return np.vstack([self.score_user(int(u)) for u in u_arr])
        valid = (labs >= 0) & (labs < len(table))
        out = np.tile(self.global_scores_, (len(u_arr), 1))
        if valid.any():
            out[valid] = table[labs[valid]]
        return out


class ItemCFModel:
    name = "item_cf"

    def __init__(
        self,
        lookback_months: int | Literal["all"] = "all",
        shrinkage: float = 0.0,
        similarity: Literal["cosine"] = "cosine",
    ):
        if similarity != "cosine":
            raise ValueError(f"Unsupported similarity metric: {similarity}")
        self.lookback_months = lookback_months
        self.shrinkage = float(shrinkage)
        self.similarity = similarity

    @staticmethod
    def _compute_similarity(mat: sparse.csr_matrix, shrinkage: float) -> np.ndarray:
        cooc = (mat.T @ mat).toarray().astype(np.float64)
        norms = np.sqrt(np.diag(cooc))
        denom = np.outer(norms, norms)
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(denom > 0.0, cooc / denom, 0.0)
        if shrinkage > 0.0:
            sim = sim * (cooc / (cooc + shrinkage))
        np.fill_diagonal(sim, 0.0)
        return sim

    def fit(self, bundle: AsOfBundle) -> "ItemCFModel":
        bundle.assert_no_future_leakage()
        self.mat_ = _weighted_interaction_matrix(bundle, self.lookback_months, None)
        self.similarity_ = self._compute_similarity(self.mat_, self.shrinkage)
        return self

    def score_user(self, user_idx: int) -> np.ndarray:
        row = self.mat_[int(user_idx)].astype(np.float64)
        return np.asarray(row @ self.similarity_, dtype=np.float64).ravel()

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        sub = self.mat_[np.asarray(user_indices, dtype=int)].astype(np.float64)
        return np.asarray(sub @ self.similarity_, dtype=np.float64)


class ClusterItemCFModel:
    name = "cluster_item_cf"

    def __init__(
        self,
        clusters: int = 5,
        min_cluster_users: int = 20,
        shrinkage: float = 0.0,
        lookback_months: int | Literal["all"] = "all",
        random_state: int = 42,
    ):
        self.clusters = int(clusters)
        self.min_cluster_users = int(min_cluster_users)
        self.shrinkage = float(shrinkage)
        self.lookback_months = lookback_months
        self.random_state = int(random_state)

    def fit(self, bundle: AsOfBundle, labels: np.ndarray | None = None) -> "ClusterItemCFModel":
        bundle.assert_no_future_leakage()
        if labels is None:
            labels, _ = fit_as_of_clusters(bundle, self.clusters, self.random_state)
        self.labels_ = np.asarray(labels, dtype=np.int32)
        self.mat_ = _weighted_interaction_matrix(bundle, self.lookback_months, None)
        self.global_sim_ = ItemCFModel._compute_similarity(self.mat_, self.shrinkage)
        self.cluster_sims_: dict[int, np.ndarray] = {}
        for lab in np.unique(self.labels_):
            if int(lab) < 0:
                continue
            idx = np.flatnonzero(self.labels_ == lab)
            if len(idx) < self.min_cluster_users:
                continue
            sub = self.mat_[idx]
            if sub.nnz == 0:
                continue
            self.cluster_sims_[int(lab)] = ItemCFModel._compute_similarity(sub, self.shrinkage)
        return self

    def score_user(self, user_idx: int) -> np.ndarray:
        u = int(user_idx)
        lab = int(self.labels_[u]) if 0 <= u < len(self.labels_) else -1
        sim = self.cluster_sims_.get(lab, self.global_sim_)
        row = self.mat_[u].astype(np.float64)
        return np.asarray(row @ sim, dtype=np.float64).ravel()

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64)
        n_q = len(u_arr)
        n_items = self.mat_.shape[1]
        if n_q == 0:
            return np.empty((0, n_items), dtype=np.float64)
        out = np.empty((n_q, n_items), dtype=np.float64)
        n_lab = len(self.labels_)
        labs = np.where((u_arr >= 0) & (u_arr < n_lab), self.labels_[np.clip(u_arr, 0, max(0, n_lab - 1))], -1)
        for lab in np.unique(labs):
            pos = np.flatnonzero(labs == lab)
            sim = self.cluster_sims_.get(int(lab), self.global_sim_)
            sub = self.mat_[u_arr[pos]].astype(np.float64)
            out[pos] = np.asarray(sub @ sim, dtype=np.float64)
        return out


class ImplicitALSModel:
    """Revised confidence-weighted implicit ALS supporting reference_cpu, batched_cpu, batched_cuda.

    Note (M04-09): Uses float64 normal-equation solves before float32 factor storage,
    distinguishing it numerically from canonical float32 normal equations. Equivalence
    between batched_cpu/batched_cuda and reference_cpu establishes consistency within
    the revised ALS family, not bit-identity with canonical historical ALS.
    """

    name = "implicit_als"

    def __init__(
        self,
        factors: int = 16,
        alpha: float = 20.0,
        regularization: float = 0.08,
        iterations: int = 5,
        random_state: int = 42,
        solver_mode: Literal["reference_cpu", "batched_cpu", "batched_cuda"] = "reference_cpu",
    ):
        if solver_mode not in ("reference_cpu", "batched_cpu", "batched_cuda"):
            raise ValueError(f"Unsupported solver_mode: {solver_mode}")
        self.factors = int(factors)
        self.alpha = float(alpha)
        self.regularization = float(regularization)
        self.iterations = int(iterations)
        self.random_state = int(random_state)
        self.solver_mode = solver_mode

    def fit(self, bundle: AsOfBundle) -> "ImplicitALSModel":
        bundle.assert_no_future_leakage()
        return self.fit_matrix(bundle.interaction_matrix.tocsr().astype(np.float32))

    def fit_matrix(self, mat: sparse.csr_matrix) -> "ImplicitALSModel":
        self.mat_ = mat.tocsr().astype(np.float32)
        mat_t = self.mat_.T.tocsr()
        n_users, n_items = self.mat_.shape
        k = max(1, min(self.factors, n_items, n_users))
        rng = np.random.default_rng(self.random_state)
        self.user_factors_ = (0.01 * rng.standard_normal((n_users, k))).astype(np.float32)
        self.item_factors_ = (0.01 * rng.standard_normal((n_items, k))).astype(np.float32)
        self.max_normal_eq_residual_ = 0.0

        for _ in range(self.iterations):
            self.user_factors_, res_u = self._solve_step(self.mat_, self.item_factors_)
            self.item_factors_, res_i = self._solve_step(mat_t, self.user_factors_)
            self.max_normal_eq_residual_ = max(self.max_normal_eq_residual_, res_u, res_i)
        return self

    def _assemble_normal_equations_batch(
        self,
        cui: sparse.csr_matrix,
        ind_csr: sparse.csr_matrix | None,
        batch_rows: np.ndarray,
        fixed64: np.ndarray,
        outer_flat: np.ndarray | None,
        base_a: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        k = fixed64.shape[1]
        if ind_csr is not None and outer_flat is not None:
            m_sub = ind_csr[batch_rows]
            a_sum = m_sub @ outer_flat
            if sparse.issparse(a_sum):
                a_sum = a_sum.toarray()
            b_sum = m_sub @ fixed64
            if sparse.issparse(b_sum):
                b_sum = b_sum.toarray()
            a_batch = a_sum.reshape(len(batch_rows), k, k) * self.alpha + base_a
            b_batch = (1.0 + self.alpha) * b_sum
            return a_batch, b_batch

        a_batch = np.empty((len(batch_rows), k, k), dtype=np.float64)
        b_batch = np.empty((len(batch_rows), k), dtype=np.float64)
        for idx_local, r in enumerate(batch_rows):
            s, e = cui.indptr[r], cui.indptr[r + 1]
            y_pos = fixed64[cui.indices[s:e]]
            a_batch[idx_local] = base_a + self.alpha * (y_pos.T @ y_pos)
            b_batch[idx_local] = (1.0 + self.alpha) * y_pos.sum(axis=0)
        return a_batch, b_batch

    def _solve_step(self, cui: sparse.csr_matrix, fixed: np.ndarray) -> tuple[np.ndarray, float]:
        n_rows = cui.shape[0]
        k = fixed.shape[1]
        reg_eye = self.regularization * np.eye(k, dtype=np.float64)
        fixed64 = fixed.astype(np.float64)
        yty = fixed64.T @ fixed64
        base_a = yty + reg_eye
        out = np.zeros((n_rows, k), dtype=np.float32)
        max_res = 0.0

        nonempty_rows = np.flatnonzero(np.diff(cui.indptr) > 0)
        if len(nonempty_rows) == 0:
            return out, 0.0

        # Vectorized normal-equation assembly when fixed dimension (e.g., 24 items) is compact
        use_vec = self.solver_mode in ("batched_cpu", "batched_cuda") and cui.shape[1] <= 128
        ind_csr = (
            sparse.csr_matrix(
                (np.ones(cui.nnz, dtype=np.float64), cui.indices, cui.indptr),
                shape=cui.shape,
            )
            if use_vec
            else None
        )
        outer_flat = (
            (fixed64[:, :, None] * fixed64[:, None, :]).reshape(cui.shape[1], k * k)
            if use_vec
            else None
        )

        if self.solver_mode == "batched_cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for ImplicitALSModel but unavailable.")
            torch.backends.cuda.matmul.allow_tf32 = False
            chunk = 8192
            for start in range(0, len(nonempty_rows), chunk):
                batch_rows = nonempty_rows[start : start + chunk]
                a_batch, b_batch = self._assemble_normal_equations_batch(
                    cui, ind_csr, batch_rows, fixed64, outer_flat, base_a
                )
                a_t = torch.as_tensor(a_batch, device="cuda", dtype=torch.float64)
                b_t = torch.as_tensor(b_batch, device="cuda", dtype=torch.float64).unsqueeze(-1)
                sol = torch.linalg.solve(a_t, b_t).squeeze(-1).cpu().numpy()
                res = float(np.max(np.abs(np.einsum("nij,nj->ni", a_batch, sol) - b_batch)))
                max_res = max(max_res, res)
                out[batch_rows] = sol.astype(np.float32)
            return out, max_res

        if self.solver_mode == "batched_cpu":
            chunk = 8192
            for start in range(0, len(nonempty_rows), chunk):
                batch_rows = nonempty_rows[start : start + chunk]
                a_batch, b_batch = self._assemble_normal_equations_batch(
                    cui, ind_csr, batch_rows, fixed64, outer_flat, base_a
                )
                sol = np.linalg.solve(a_batch, b_batch[..., None])[..., 0]
                res = float(np.max(np.abs(np.einsum("nij,nj->ni", a_batch, sol) - b_batch)))
                max_res = max(max_res, res)
                out[batch_rows] = sol.astype(np.float32)
            return out, max_res

        for r in nonempty_rows:
            s, e = cui.indptr[r], cui.indptr[r + 1]
            y_pos = fixed64[cui.indices[s:e]]
            a = base_a + self.alpha * (y_pos.T @ y_pos)
            b = (1.0 + self.alpha) * y_pos.sum(axis=0)
            sol = np.linalg.solve(a, b)
            res = float(np.max(np.abs(a @ sol - b)))
            max_res = max(max_res, res)
            out[r] = sol.astype(np.float32)
        return out, max_res

    def score_user(self, user_idx: int) -> np.ndarray:
        u64 = np.asarray(self.user_factors_[int(user_idx)], dtype=np.float64)
        v64 = np.asarray(self.item_factors_, dtype=np.float64)
        return np.einsum("k,ik->i", u64, v64, optimize=False)

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64)
        if len(u_arr) == 0:
            return np.empty((0, self.item_factors_.shape[0]), dtype=np.float64)
        u64 = np.asarray(self.user_factors_[u_arr], dtype=np.float64)
        v64 = np.asarray(self.item_factors_, dtype=np.float64)
        return np.einsum("uk,ik->ui", u64, v64, optimize=False)


class SharedNeighborStore:
    """Reusable top-Kmax neighbor store shared across k <= Kmax, seeds, HPRR, GBDT, and ablations (Phase B/D)."""

    def __init__(
        self,
        persistent_cache: PersistentScientificCache | None = None,
        telemetry: ProgressTelemetryTracker | None = None,
    ) -> None:
        self.persistent_cache = persistent_cache
        self.telemetry = telemetry
        self._norm_indices: dict[tuple[int, str, str, str], NormalizedReferenceIndex] = {}
        # (origin, registry_sha, feature_source, dtype) -> {"k": int, "users": dict[int, tuple[np.ndarray, np.ndarray]]}
        self._ram_neighbors: dict[tuple[int, str, str, str], dict[str, Any]] = {}
        self.neighbor_hits: int = 0
        self.neighbor_misses: int = 0
        self.prefix_reuses: int = 0

    def clear(self) -> None:
        for idx in self._norm_indices.values():
            idx.release_gpu()
        self._norm_indices.clear()
        self._ram_neighbors.clear()

    def get_normalized_index(
        self,
        bundle: AsOfBundle,
        feature_source: Literal["combined", "profile_only"],
        dtype: Literal["float64", "float32"],
    ) -> NormalizedReferenceIndex:
        fps = bundle.content_fingerprints()
        feat_sha = (
            fps["profile_features_sha256"]
            if feature_source == "profile_only"
            else fps["combined_features_sha256"]
        )
        key = (
            int(bundle.origin_date),
            fps["user_registry_sha256"],
            feat_sha,
            fps["transformer_sha256"],
            str(feature_source),
            str(dtype),
        )
        if key not in self._norm_indices:
            feats = bundle.profile_features if feature_source == "profile_only" else bundle.combined_features
            self._norm_indices[key] = NormalizedReferenceIndex(feats.tocsr(), dtype=dtype)
        return self._norm_indices[key]

    def get_or_compute_neighbors(
        self,
        bundle: AsOfBundle,
        query_indices: np.ndarray,
        *,
        n_neighbors: int,
        prefetch_k: int | None = None,
        feature_source: Literal["combined", "profile_only"] = "combined",
        dtype: Literal["float64", "float32"] = "float64",
        device: Literal["numpy", "cuda"] = "numpy",
        query_block: int | None = None,
        ref_block: int | None = None,
        max_block_memory_bytes: int | None = None,
        interrupt_after_q_blocks: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        qs = np.asarray(query_indices, dtype=np.int64)
        if len(qs) == 0:
            return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.int64)

        fps = bundle.content_fingerprints()
        reg_sha = fps["user_registry_sha256"]
        feat_sha = (
            fps["profile_features_sha256"]
            if feature_source == "profile_only"
            else fps["combined_features_sha256"]
        )
        store_key = (
            int(bundle.origin_date),
            reg_sha,
            feat_sha,
            fps["product_ids_sha256"],
            fps["policy_sha256"],
            fps["transformer_sha256"],
            str(feature_source),
            str(device),
            str(dtype),
        )
        entry = self._ram_neighbors.setdefault(store_key, {"k": 0, "users": {}})
        k_req = min(max(0, len(bundle.customer_ids) - 1), int(n_neighbors))
        k_compute = min(max(0, len(bundle.customer_ids) - 1), max(int(n_neighbors), int(prefetch_k or n_neighbors)))

        if k_req == 0:
            return np.empty((len(qs), 0), dtype=np.float64), np.empty((len(qs), 0), dtype=np.int64)

        # Check RAM store first (valid if stored user has >= k_req neighbors)
        users_map: dict[int, tuple[np.ndarray, np.ndarray]] = entry["users"]
        missing_u = sorted({int(u) for u in qs if int(u) not in users_map or len(users_map[int(u)][0]) < k_req})

        if not missing_u:
            self.neighbor_hits += 1
            if entry["k"] > k_req:
                self.prefix_reuses += 1
            d_out = np.vstack([users_map[int(u)][0][:k_req] for u in qs])
            i_out = np.vstack([users_map[int(u)][1][:k_req] for u in qs])
            return d_out, i_out

        missing_arr = np.asarray(missing_u, dtype=np.int64)
        qset_sha = hashlib.sha256(missing_arr.tobytes()).hexdigest()

        base_disk_fields = {
            "origin_date": int(bundle.origin_date),
            "registry_sha256": reg_sha,
            "feature_matrix_sha256": feat_sha,
            "product_ids_sha256": fps["product_ids_sha256"],
            "policy_sha256": fps["policy_sha256"],
            "transformer_sha256": fps["transformer_sha256"],
            "source_data_digest": fps["source_data_digest"],
            "feature_source": str(feature_source),
            "device": str(device),
            "dtype": str(dtype),
            "exclude_self_before_topk": True,
            "query_set_sha256": qset_sha,
            "code_version": PACKAGE_VERSION,
        }

        # Check persistent disk cache for exact or larger-k superset on this query batch
        cache_key = None
        if self.persistent_cache is not None and self.persistent_cache.enabled:
            candidate_ks = [k_compute] if k_compute == k_req else [k_compute, k_req]
            for ck in candidate_ks:
                c_key = self.persistent_cache.make_key("neighbors", {**base_disk_fields, "n_neighbors": int(ck)})
                hit, arrs = self.persistent_cache.get_arrays("neighbors", c_key)
                if hit and arrs is not None and np.array_equal(arrs["q_idx"], missing_arr):
                    d_loaded = arrs["distances"]
                    i_loaded = arrs["indices"]
                    for row_i, u in enumerate(missing_u):
                        users_map[u] = (d_loaded[row_i], i_loaded[row_i])
                    entry["k"] = max(int(entry["k"]), int(d_loaded.shape[1]))
                    self.neighbor_hits += 1
                    if d_loaded.shape[1] > k_req:
                        self.prefix_reuses += 1
                    d_out = np.vstack([users_map[int(u)][0][:k_req] for u in qs])
                    i_out = np.vstack([users_map[int(u)][1][:k_req] for u in qs])
                    return d_out, i_out
            cache_key = self.persistent_cache.make_key("neighbors", {**base_disk_fields, "n_neighbors": int(k_compute)})

        self.neighbor_misses += 1
        norm_idx = self.get_normalized_index(bundle, feature_source, dtype)
        if query_block is None or ref_block is None:
            qb, rb, mem_cap = auto_tune_neighbor_blocks(
                norm_idx.n_ref,
                len(missing_arr),
                device=device,
                dtype=dtype,
                max_block_memory_bytes=max_block_memory_bytes,
            )
            qb = int(query_block) if query_block is not None else qb
            rb = int(ref_block) if ref_block is not None else rb
        else:
            qb = int(query_block)
            rb = int(ref_block)
            elem_bytes = 8 if dtype == "float64" else 4
            mem_cap = (
                int(max_block_memory_bytes)
                if max_block_memory_bytes is not None
                else max(128 * 1024 * 1024, qb * rb * elem_bytes)
            )

        cfg = BlockedNeighborConfig(
            n_neighbors=k_compute,
            exclude_self_before_topk=True,
            query_block=qb,
            ref_block=rb,
            max_block_memory_bytes=mem_cap,
            dtype=dtype,
            device=device,
        )
        blk_dir = (
            self.persistent_cache.block_checkpoint_dir("neighbor_blocks", cache_key)
            if (self.persistent_cache is not None and self.persistent_cache.enabled and cache_key is not None)
            else None
        )

        def _prog(done_b: int, tot_b: int, elapsed: float, q_in_blk: int) -> None:
            if self.telemetry is not None:
                done_q = min(len(missing_arr), done_b * qb)
                self.telemetry.emit(
                    substep=f"neighbors_{feature_source}_{device}_k{k_compute}",
                    origin_date=bundle.origin_date,
                    blocks_completed=done_b,
                    blocks_total=tot_b,
                    elapsed_seconds=elapsed,
                    throughput_per_sec=done_q / max(elapsed, 1e-6),
                    cache_hits=self.neighbor_hits,
                    cache_misses=self.neighbor_misses,
                )

        pin_ctx = (
            self.persistent_cache.pin_path(blk_dir)
            if (self.persistent_cache is not None and blk_dir is not None)
            else nullcontext()
        )
        with pin_ctx:
            d_new, i_new = blocked_cosine_neighbors(
                norm_idx.ref_normed,
                missing_arr,
                cfg,
                normalized_index=norm_idx,
                block_checkpoint_dir=blk_dir,
                checkpoint_signature=cache_key,
                persistent_cache=self.persistent_cache,
                progress_callback=_prog if self.telemetry is not None else None,
                interrupt_after_q_blocks=interrupt_after_q_blocks,
            )

        if self.persistent_cache is not None and self.persistent_cache.enabled and cache_key is not None:
            self.persistent_cache.put_arrays(
                "neighbors",
                cache_key,
                {"q_idx": missing_arr, "distances": d_new, "indices": i_new},
                provenance={
                    "origin_date": int(bundle.origin_date),
                    "feature_source": str(feature_source),
                    "dtype": str(dtype),
                    "device": str(device),
                    "k": int(k_compute),
                    "n_queries": int(len(missing_arr)),
                },
            )
            self.persistent_cache.cleanup_block_checkpoint_dir("neighbor_blocks", cache_key)

        for row_i, u in enumerate(missing_u):
            users_map[u] = (d_new[row_i], i_new[row_i])
        entry["k"] = max(int(entry["k"]), int(d_new.shape[1]))

        d_out = np.vstack([users_map[int(u)][0][:k_req] for u in qs])
        i_out = np.vstack([users_map[int(u)][1][:k_req] for u in qs])
        return d_out, i_out


class DemographicNeighborModel:
    def __init__(
        self,
        neighbors: int = 50,
        backend: Literal["sklearn_historical", "blocked_revised_cpu", "blocked_revised_cuda"] = "blocked_revised_cpu",
        feature_source: Literal["combined", "profile_only"] = "combined",
        dtype: Literal["float64", "float32"] = "float64",
        query_block: int | None = None,
        ref_block: int | None = None,
        max_block_memory_bytes: int | None = None,
        prefetch_k: int | None = None,
        shared_neighbor_store: SharedNeighborStore | None = None,
        persistent_cache: PersistentScientificCache | None = None,
    ):
        self.neighbors = int(neighbors)
        self.backend = backend
        self.feature_source = feature_source
        self.dtype = dtype
        self.query_block = query_block
        self.ref_block = ref_block
        self.max_block_memory_bytes = max_block_memory_bytes
        self.prefetch_k = prefetch_k
        self.shared_neighbor_store = shared_neighbor_store
        self.persistent_cache = persistent_cache

    def fit(self, bundle: AsOfBundle) -> "DemographicNeighborModel":
        bundle.assert_no_future_leakage()
        self.bundle_ = bundle
        self.train_matrix_ = bundle.interaction_matrix.tocsr().astype(np.float32)
        self.features_ = (
            bundle.profile_features if self.feature_source == "profile_only" else bundle.combined_features
        ).tocsr()
        self.score_cache_: dict[int, np.ndarray] = {}
        self.nn_ = None
        self.normalized_index_: NormalizedReferenceIndex | None = None
        if self.backend == "sklearn_historical":
            k = min(max(2, self.neighbors + 1), self.features_.shape[0])
            self.nn_ = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
            self.nn_.fit(self.features_.astype(np.float32))
        elif self.shared_neighbor_store is not None:
            self.normalized_index_ = self.shared_neighbor_store.get_normalized_index(
                bundle, self.feature_source, self.dtype
            )
        else:
            self.normalized_index_ = NormalizedReferenceIndex(self.features_, dtype=self.dtype)
        return self

    def prime_cache(self, user_indices: np.ndarray, *, interrupt_after_q_blocks: int | None = None) -> None:
        missing = sorted({int(u) for u in user_indices if int(u) not in self.score_cache_})
        if not missing:
            return
        qs = np.asarray(missing, dtype=np.int64)
        pcache = self.persistent_cache or (
            self.shared_neighbor_store.persistent_cache if self.shared_neighbor_store is not None else None
        )
        prop_key = None
        if pcache is not None and pcache.enabled and hasattr(self, "bundle_"):
            fps = self.bundle_.content_fingerprints()
            feat_sha = (
                fps["profile_features_sha256"]
                if self.feature_source == "profile_only"
                else fps["combined_features_sha256"]
            )
            prop_key = pcache.make_key(
                "propensities",
                {
                    "origin_date": int(self.bundle_.origin_date),
                    "registry_sha256": fps["user_registry_sha256"],
                    "feature_matrix_sha256": feat_sha,
                    "interaction_matrix_sha256": fps["interaction_matrix_sha256"],
                    "product_ids_sha256": fps["product_ids_sha256"],
                    "policy_sha256": fps["policy_sha256"],
                    "transformer_sha256": fps["transformer_sha256"],
                    "source_data_digest": fps["source_data_digest"],
                    "feature_source": str(self.feature_source),
                    "backend": str(self.backend),
                    "dtype": str(self.dtype),
                    "neighbors": int(self.neighbors),
                    "exclude_self": True,
                    "query_set_sha256": hashlib.sha256(qs.tobytes()).hexdigest(),
                    "code_version": PACKAGE_VERSION,
                },
            )
            hit, arrs = pcache.get_arrays("propensities", prop_key)
            if hit and arrs is not None and np.array_equal(arrs["q_idx"], qs):
                scores = arrs["scores"]
                for row_k, u in enumerate(missing):
                    self.score_cache_[u] = scores[row_k]
                return

        if self.backend == "sklearn_historical":
            dists, inds = self.nn_.kneighbors(self.features_[qs].astype(np.float32), return_distance=True)
            scores = propensity_from_neighbors(dists, inds, qs, self.train_matrix_, exclude_self=True)
        else:
            dev: Literal["numpy", "cuda"] = "cuda" if self.backend == "blocked_revised_cuda" else "numpy"
            if self.shared_neighbor_store is not None and hasattr(self, "bundle_"):
                dists, inds = self.shared_neighbor_store.get_or_compute_neighbors(
                    self.bundle_,
                    qs,
                    n_neighbors=self.neighbors,
                    prefetch_k=self.prefetch_k,
                    feature_source=self.feature_source,
                    dtype=self.dtype,
                    device=dev,
                    query_block=self.query_block,
                    ref_block=self.ref_block,
                    max_block_memory_bytes=self.max_block_memory_bytes,
                    interrupt_after_q_blocks=interrupt_after_q_blocks,
                )
            else:
                qb, rb, mem_cap = auto_tune_neighbor_blocks(
                    self.features_.shape[0],
                    len(qs),
                    device=dev,
                    dtype=self.dtype,
                    max_block_memory_bytes=self.max_block_memory_bytes,
                )
                cfg = BlockedNeighborConfig(
                    n_neighbors=self.neighbors,
                    exclude_self_before_topk=True,
                    query_block=int(self.query_block) if self.query_block is not None else qb,
                    ref_block=int(self.ref_block) if self.ref_block is not None else rb,
                    max_block_memory_bytes=mem_cap,
                    dtype=self.dtype,
                    device=dev,
                )
                dists, inds = blocked_cosine_neighbors(
                    self.features_,
                    qs,
                    cfg,
                    normalized_index=self.normalized_index_,
                    interrupt_after_q_blocks=interrupt_after_q_blocks,
                )
            scores = propensity_from_neighbors(
                dists, inds, qs, self.train_matrix_, exclude_self=True, max_neighbors=self.neighbors
            )

        if pcache is not None and pcache.enabled and prop_key is not None:
            pcache.put_arrays(
                "propensities",
                prop_key,
                {"q_idx": qs, "scores": scores},
                provenance={"neighbors": int(self.neighbors), "n_queries": int(len(qs))},
            )

        for row_k, u in enumerate(missing):
            self.score_cache_[u] = scores[row_k]

    def score_user(self, user_idx: int) -> np.ndarray:
        u = int(user_idx)
        if u not in self.score_cache_:
            self.prime_cache(np.array([u], dtype=np.int64))
        return self.score_cache_[u].copy()

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64)
        if len(u_arr) == 0:
            return np.empty((0, self.train_matrix_.shape[1]), dtype=np.float64)
        self.prime_cache(u_arr)
        return np.vstack([self.score_cache_[int(u)] for u in u_arr])


@dataclass(frozen=True)
class HPRRConfig:
    mode: Literal["full", "logistic_only", "auxiliary_only"] = "full"
    logistic_C: float = 1.0
    class_weight: Literal["balanced"] | None = "balanced"
    neighbors: int = 50
    auxiliary_weight: float = 0.2
    standardize_features: bool = False
    include_user_product_interactions: bool = False
    drop_features: tuple[str, ...] = ()
    demographic_feature_source: Literal["combined", "profile_only"] = "combined"
    neighbor_backend: Literal["sklearn_historical", "blocked_revised_cpu", "blocked_revised_cuda"] = "blocked_revised_cpu"
    neighbor_dtype: Literal["float64", "float32"] = "float64"
    als_factors: int = 16
    als_alpha: float = 20.0
    als_regularization: float = 0.08
    als_iterations: int = 5
    als_solver_mode: Literal["reference_cpu", "batched_cpu", "batched_cuda"] = "reference_cpu"
    clusters: int = 5
    min_cluster_users: int = 20
    item_cf_shrinkage: float = 0.0
    random_state: int = 42


def build_hprr_ablation_config(ablation_id: str, base_config: HPRRConfig = HPRRConfig()) -> HPRRConfig:
    """Validated factory mapping HYPERPARAMETER_SEARCH_PLAN ablation IDs to HPRRConfig (M04C-NEW-04)."""
    if ablation_id not in HPRR_ABLATION_SPECS:
        raise ValueError(f"Unknown HPRR ablation_id '{ablation_id}'. Allowed: {sorted(HPRR_ABLATION_SPECS)}")
    overrides = HPRR_ABLATION_SPECS[ablation_id]
    return replace(base_config, **overrides)


class AuxiliaryModelCache:
    """Bounded LRU + disk-persistent decoupled cache sharing base aux, top-Kmax neighbors, and feature frames."""

    def __init__(
        self,
        max_entries: int = 16,
        *,
        persistent_cache: PersistentScientificCache | None = None,
        telemetry: ProgressTelemetryTracker | None = None,
        prefetch_max_neighbors: int | None = None,
        neighbor_query_block: int | None = None,
        neighbor_ref_block: int | None = None,
        neighbor_max_block_memory_bytes: int | None = None,
    ) -> None:
        self._store: OrderedDict[str, dict] = OrderedDict()
        self._base_aux_store: OrderedDict[str, dict] = OrderedDict()
        self._feature_frame_store: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self.max_entries: int = max(1, int(max_entries))
        self.persistent_cache = persistent_cache
        self.telemetry = telemetry
        self.prefetch_max_neighbors = prefetch_max_neighbors
        self.neighbor_query_block = neighbor_query_block
        self.neighbor_ref_block = neighbor_ref_block
        self.neighbor_max_block_memory_bytes = neighbor_max_block_memory_bytes
        self.neighbor_store = SharedNeighborStore(persistent_cache=persistent_cache, telemetry=telemetry)
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.base_aux_reuses: int = 0
        self.feature_frame_hits: int = 0
        self.feature_frame_misses: int = 0

    def clear(self) -> None:
        self._store.clear()
        self._base_aux_store.clear()
        self._feature_frame_store.clear()
        self.neighbor_store.clear()

    @staticmethod
    def make_key(bundle: AsOfBundle, cfg: HPRRConfig) -> str:
        fps = bundle.content_fingerprints()
        feat_sha = (
            fps["profile_features_sha256"]
            if cfg.demographic_feature_source == "profile_only"
            else fps["combined_features_sha256"]
        )
        payload = {
            "origin_date": int(bundle.origin_date),
            "registry_sha256": fps["user_registry_sha256"],
            "product_ids_sha256": fps["product_ids_sha256"],
            "policy_sha256": fps["policy_sha256"],
            "interaction_matrix_sha256": fps["interaction_matrix_sha256"],
            "feature_matrix_sha256": feat_sha,
            "profiles_sha256": fps["profiles_sha256"],
            "transformer_sha256": fps["transformer_sha256"],
            "source_data_digest": fps["source_data_digest"],
            "clusters": cfg.clusters,
            "min_cluster_users": cfg.min_cluster_users,
            "item_cf_shrinkage": cfg.item_cf_shrinkage,
            "als_factors": cfg.als_factors,
            "als_alpha": cfg.als_alpha,
            "als_regularization": cfg.als_regularization,
            "als_iterations": cfg.als_iterations,
            "als_solver_mode": cfg.als_solver_mode,
            "neighbors": cfg.neighbors,
            "neighbor_backend": cfg.neighbor_backend,
            "neighbor_dtype": cfg.neighbor_dtype,
            "demographic_feature_source": cfg.demographic_feature_source,
            "random_state": cfg.random_state,
            "code_version": PACKAGE_VERSION,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def make_base_aux_key(bundle: AsOfBundle, cfg: HPRRConfig) -> str:
        """Key for clusters + ClusterItemCF + ALS + SegmentPop (independent of cfg.neighbors, full content identity!)."""
        fps = bundle.content_fingerprints()
        feat_sha = (
            fps["profile_features_sha256"]
            if cfg.demographic_feature_source == "profile_only"
            else fps["combined_features_sha256"]
        )
        payload = {
            "origin_date": int(bundle.origin_date),
            "registry_sha256": fps["user_registry_sha256"],
            "product_ids_sha256": fps["product_ids_sha256"],
            "policy_sha256": fps["policy_sha256"],
            "interaction_matrix_sha256": fps["interaction_matrix_sha256"],
            "feature_matrix_sha256": feat_sha,
            "transformer_sha256": fps["transformer_sha256"],
            "source_data_digest": fps["source_data_digest"],
            "clusters": cfg.clusters,
            "min_cluster_users": cfg.min_cluster_users,
            "item_cf_shrinkage": cfg.item_cf_shrinkage,
            "als_factors": cfg.als_factors,
            "als_alpha": cfg.als_alpha,
            "als_regularization": cfg.als_regularization,
            "als_iterations": cfg.als_iterations,
            "als_solver_mode": cfg.als_solver_mode,
            "demographic_feature_source": cfg.demographic_feature_source,
            "random_state": cfg.random_state,
            "code_version": PACKAGE_VERSION,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _get_or_fit_base_aux(self, bundle: AsOfBundle, cfg: HPRRConfig) -> dict:
        bkey = self.make_base_aux_key(bundle, cfg)
        if bkey in self._base_aux_store:
            self._base_aux_store.move_to_end(bkey)
            self.base_aux_reuses += 1
            return self._base_aux_store[bkey]

        pcache = self.persistent_cache
        if pcache is not None and pcache.enabled:
            disk_key = pcache.make_key("auxiliary", {"base_aux_key": bkey})
            hit, loaded = pcache.get_pickle("auxiliary", disk_key)
            if hit and loaded is not None:
                self._base_aux_store[bkey] = loaded
                self.base_aux_reuses += 1
                while len(self._base_aux_store) > self.max_entries:
                    self._base_aux_store.popitem(last=False)
                return loaded
        else:
            disk_key = None

        # Fit base components individually with optional per-component persistent caching (Phase D/E)
        t0 = time.perf_counter()
        fps = bundle.content_fingerprints()
        labels, _ = fit_as_of_clusters(
            bundle,
            n_clusters=cfg.clusters,
            random_state=cfg.random_state,
            use_profile_only=(cfg.demographic_feature_source == "profile_only"),
        )
        c_cf = ClusterItemCFModel(
            clusters=cfg.clusters,
            min_cluster_users=cfg.min_cluster_users,
            shrinkage=cfg.item_cf_shrinkage,
            random_state=cfg.random_state,
        ).fit(bundle, labels=labels)

        als_disk_key = None
        als = None
        if pcache is not None and pcache.enabled:
            als_disk_key = pcache.make_key(
                "als_factors",
                {
                    "origin_date": int(bundle.origin_date),
                    "registry_sha256": fps["user_registry_sha256"],
                    "product_ids_sha256": fps["product_ids_sha256"],
                    "policy_sha256": fps["policy_sha256"],
                    "interaction_matrix_sha256": fps["interaction_matrix_sha256"],
                    "source_data_digest": fps["source_data_digest"],
                    "factors": cfg.als_factors,
                    "alpha": cfg.als_alpha,
                    "regularization": cfg.als_regularization,
                    "iterations": cfg.als_iterations,
                    "solver_mode": cfg.als_solver_mode,
                    "random_state": cfg.random_state,
                    "code_version": PACKAGE_VERSION,
                },
            )
            hit_als, loaded_als = pcache.get_pickle("als_factors", als_disk_key)
            if hit_als and loaded_als is not None:
                als = loaded_als
        if als is None:
            als = ImplicitALSModel(
                factors=cfg.als_factors,
                alpha=cfg.als_alpha,
                regularization=cfg.als_regularization,
                iterations=cfg.als_iterations,
                random_state=cfg.random_state,
                solver_mode=cfg.als_solver_mode,
            ).fit(bundle)
            if pcache is not None and pcache.enabled and als_disk_key is not None:
                pcache.put_pickle(
                    "als_factors",
                    als_disk_key,
                    als,
                    provenance={"origin_date": int(bundle.origin_date), "seed": int(cfg.random_state)},
                )

        seg = SegmentPopularityModel(clusters=cfg.clusters, random_state=cfg.random_state).fit(bundle, labels=labels)
        base_models = {
            "cluster_item_cf": c_cf,
            "als": als,
            "segment_popularity": seg,
        }
        if pcache is not None and pcache.enabled and disk_key is not None:
            pcache.put_pickle(
                "auxiliary",
                disk_key,
                base_models,
                provenance={"origin_date": int(bundle.origin_date), "seed": int(cfg.random_state)},
            )
        if self.telemetry is not None:
            self.telemetry.emit(
                substep="fit_base_auxiliary_components",
                origin_date=bundle.origin_date,
                seed=cfg.random_state,
                elapsed_seconds=time.perf_counter() - t0,
                cache_hits=self.hits + self.base_aux_reuses,
                cache_misses=self.misses,
            )

        self._base_aux_store[bkey] = base_models
        while len(self._base_aux_store) > self.max_entries:
            self._base_aux_store.popitem(last=False)
        return base_models

    def get_or_fit(self, bundle: AsOfBundle, cfg: HPRRConfig) -> dict:
        bundle.assert_no_future_leakage()
        key = self.make_key(bundle, cfg)
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return self._store[key]
        self.misses += 1
        base_models = self._get_or_fit_base_aux(bundle, cfg)
        dem = DemographicNeighborModel(
            neighbors=cfg.neighbors,
            backend=cfg.neighbor_backend,
            feature_source=cfg.demographic_feature_source,
            dtype=cfg.neighbor_dtype,
            query_block=self.neighbor_query_block,
            ref_block=self.neighbor_ref_block,
            max_block_memory_bytes=self.neighbor_max_block_memory_bytes,
            prefetch_k=self.prefetch_max_neighbors,
            shared_neighbor_store=self.neighbor_store,
            persistent_cache=self.persistent_cache,
        ).fit(bundle)
        models = {
            "cluster_item_cf": base_models["cluster_item_cf"],
            "als": base_models["als"],
            "segment_popularity": base_models["segment_popularity"],
            "demographic": dem,
        }
        self._store[key] = models
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
            self.evictions += 1
        return models

    def get_or_build_feature_frame(
        self,
        pairs_df: pd.DataFrame,
        bundle: AsOfBundle,
        cfg: HPRRConfig,
        *,
        include_interactions: bool,
        chunk_size: int | None = None,
        interrupt_after_chunks: int | None = None,
    ) -> pd.DataFrame:
        fps = bundle.content_fingerprints()
        pair_sha = supervised_pair_hash(pairs_df)
        aux_key = self.make_key(bundle, cfg)
        fkey = hashlib.sha256(
            json.dumps(
                {
                    "pair_sha": pair_sha,
                    "aux_key": aux_key,
                    "bundle_content_sha256": fps["bundle_content_sha256"],
                    "include_interactions": bool(include_interactions),
                    "code_version": PACKAGE_VERSION,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        if fkey in self._feature_frame_store:
            self._feature_frame_store.move_to_end(fkey)
            self.feature_frame_hits += 1
            return self._feature_frame_store[fkey]

        pcache = self.persistent_cache
        disk_key = None
        if pcache is not None and pcache.enabled:
            disk_key = pcache.make_key("supervised_features", {"fkey": fkey})
            hit, loaded_df = pcache.get_pickle("supervised_features", disk_key)
            if hit and loaded_df is not None:
                self._feature_frame_store[fkey] = loaded_df
                self.feature_frame_hits += 1
                while len(self._feature_frame_store) > max(4, self.max_entries):
                    self._feature_frame_store.popitem(last=False)
                return loaded_df

        self.feature_frame_misses += 1
        aux = self.get_or_fit(bundle, cfg)
        chunk_dir = (
            pcache.block_checkpoint_dir("supervised_features", disk_key)
            if (pcache is not None and pcache.enabled and disk_key is not None and chunk_size is not None)
            else None
        )
        pin_ctx = pcache.pin_path(chunk_dir) if (pcache is not None and chunk_dir is not None) else nullcontext()
        with pin_ctx:
            feat_df = build_hprr_feature_frame(
                pairs_df,
                bundle,
                aux["cluster_item_cf"],
                aux["als"],
                aux["segment_popularity"],
                aux["demographic"],
                include_interactions=include_interactions,
                chunk_size=chunk_size,
                chunk_checkpoint_dir=chunk_dir,
                chunk_signature=fkey,
                interrupt_after_chunks=interrupt_after_chunks,
                telemetry=self.telemetry,
            )
        if pcache is not None and pcache.enabled and disk_key is not None:
            pcache.put_pickle(
                "supervised_features",
                disk_key,
                feat_df,
                provenance={
                    "origin_date": int(bundle.origin_date),
                    "n_rows": int(len(feat_df)),
                    "include_interactions": bool(include_interactions),
                },
            )
            if chunk_dir is not None:
                pcache.cleanup_block_checkpoint_dir("supervised_features", disk_key)
        self._feature_frame_store[fkey] = feat_df
        while len(self._feature_frame_store) > max(4, self.max_entries):
            self._feature_frame_store.popitem(last=False)
        return feat_df


def fit_hprr_auxiliary_components(bundle: AsOfBundle, cfg: HPRRConfig) -> dict:
    bundle.assert_no_future_leakage()
    labels, _ = fit_as_of_clusters(
        bundle,
        n_clusters=cfg.clusters,
        random_state=cfg.random_state,
        use_profile_only=(cfg.demographic_feature_source == "profile_only"),
    )
    c_cf = ClusterItemCFModel(
        clusters=cfg.clusters,
        min_cluster_users=cfg.min_cluster_users,
        shrinkage=cfg.item_cf_shrinkage,
        random_state=cfg.random_state,
    ).fit(bundle, labels=labels)
    als = ImplicitALSModel(
        factors=cfg.als_factors,
        alpha=cfg.als_alpha,
        regularization=cfg.als_regularization,
        iterations=cfg.als_iterations,
        random_state=cfg.random_state,
        solver_mode=cfg.als_solver_mode,
    ).fit(bundle)
    seg = SegmentPopularityModel(clusters=cfg.clusters, random_state=cfg.random_state).fit(bundle, labels=labels)
    dem = DemographicNeighborModel(
        neighbors=cfg.neighbors,
        backend=cfg.neighbor_backend,
        feature_source=cfg.demographic_feature_source,
        dtype=cfg.neighbor_dtype,
    ).fit(bundle)
    return {
        "cluster_item_cf": c_cf,
        "als": als,
        "segment_popularity": seg,
        "demographic": dem,
    }


def _build_hprr_feature_slice_vectorized(
    u_s: np.ndarray,
    j_s: np.ndarray,
    rid_s: np.ndarray,
    bundle: AsOfBundle,
    cluster_cf: ClusterItemCFModel,
    als: ImplicitALSModel,
    seg_pop: SegmentPopularityModel,
    demo: DemographicNeighborModel,
    prod_pop: np.ndarray,
    user_train_cnt: np.ndarray,
    age_col: np.ndarray,
    sen_col: np.ndarray,
    include_interactions: bool,
) -> pd.DataFrame:
    unique_u, inv_u = np.unique(u_s, return_inverse=True)
    c_cf = normalize_scores_batch(cluster_cf.score_batch(unique_u))
    c_als = normalize_scores_batch(als.score_batch(unique_u))
    c_seg = normalize_scores_batch(seg_pop.score_batch(unique_u))
    c_dem = normalize_scores_batch(demo.score_batch(unique_u))

    cid_arr = np.asarray(bundle.customer_ids, dtype=object)
    cols: dict[str, Any] = {
        "row_id": rid_s.astype(np.int64, copy=False),
        "origin_date": np.full(len(u_s), int(bundle.origin_date), dtype=np.int64),
        "customer_id": cid_arr[u_s],
        "user_idx": u_s.astype(np.int64, copy=False),
        "item_idx": j_s.astype(np.int64, copy=False),
        "cluster_item_cf_score": c_cf[inv_u, j_s],
        "als_score": c_als[inv_u, j_s],
        "segment_popularity_score": c_seg[inv_u, j_s],
        "demographic_neighbor_propensity_score": c_dem[inv_u, j_s],
        "product_popularity": prod_pop[j_s],
        "customer_training_product_count": user_train_cnt[u_s],
        "age": age_col[u_s],
        "seniority_months": sen_col[u_s],
    }
    if include_interactions:
        for u_col, i_col in INTERACTION_FEATURE_PAIRS:
            uv = cols[u_col]
            iv = cols[i_col]
            valid = np.isfinite(uv) & np.isfinite(iv)
            cols[f"{u_col}__x__{i_col}"] = np.where(valid, uv * iv, np.nan)
    return pd.DataFrame(cols)


def build_hprr_feature_frame(
    pairs_df: pd.DataFrame,
    bundle: AsOfBundle,
    cluster_cf: ClusterItemCFModel,
    als: ImplicitALSModel,
    seg_pop: SegmentPopularityModel,
    demo: DemographicNeighborModel,
    include_interactions: bool = False,
    *,
    chunk_size: int | None = None,
    chunk_checkpoint_dir: Path | None = None,
    chunk_signature: str | None = None,
    interrupt_after_chunks: int | None = None,
    telemetry: ProgressTelemetryTracker | None = None,
) -> pd.DataFrame:
    """Vectorized row_id-indexed relevance features for ONE origin bundle (Phase C/E)."""
    bundle.assert_no_future_leakage()
    if "row_id" not in pairs_df.columns:
        raise ValueError("pairs_df must contain stable row_id.")
    if "origin_date" in pairs_df.columns and not pairs_df.empty:
        unique_o = set(int(x) for x in pairs_df["origin_date"].unique().tolist())
        if unique_o != {bundle.origin_date}:
            raise TemporalLeakageError(
                f"build_hprr_feature_frame origin mismatch: pairs have {unique_o}, bundle has {bundle.origin_date}."
            )

    base_cols = [
        "row_id",
        "origin_date",
        "customer_id",
        "user_idx",
        "item_idx",
        *BASE_RELEVANCE_FEATURES,
    ]
    if include_interactions:
        base_cols.extend(f"{a}__x__{b}" for a, b in INTERACTION_FEATURE_PAIRS)

    if pairs_df.empty:
        return pd.DataFrame(columns=base_cols)

    u_all = pairs_df["user_idx"].to_numpy(dtype=np.int64)
    j_all = pairs_df["item_idx"].to_numpy(dtype=np.int64)
    rid_all = pairs_df["row_id"].to_numpy(dtype=np.int64)
    if np.any(u_all < 0) or np.any(u_all >= len(bundle.customer_ids)):
        raise ValueError("Out-of-bounds user_idx in pairs_df.")

    # Stable sort by user_idx matching Mission 04E groupby("user_idx", sort=True)
    order = np.argsort(u_all, kind="mergesort")
    u_s = u_all[order]
    j_s = j_all[order]
    rid_s = rid_all[order]

    prod_pop, user_train_cnt, age_col, sen_col = bundle.cached_hprr_static_arrays()

    if chunk_size is None or len(u_s) <= int(chunk_size):
        demo.prime_cache(np.unique(u_s))
        feat_df = _build_hprr_feature_slice_vectorized(
            u_s,
            j_s,
            rid_s,
            bundle,
            cluster_cf,
            als,
            seg_pop,
            demo,
            prod_pop,
            user_train_cnt,
            age_col,
            sen_col,
            include_interactions,
        )
    else:
        c_sz = max(1, int(chunk_size))
        n_total = len(u_s)
        n_chunks = (n_total + c_sz - 1) // c_sz
        sig = hashlib.sha256(
            json.dumps(
                {
                    "caller_signature": chunk_signature,
                    "bundle_content_sha256": bundle.content_fingerprints()["bundle_content_sha256"],
                    "pair_sha256": supervised_pair_hash(pairs_df),
                    "include_interactions": bool(include_interactions),
                    "chunk_size": int(c_sz),
                    "demo_neighbors": int(getattr(demo, "neighbors", -1)),
                    "demo_feature_source": str(getattr(demo, "feature_source", "")),
                    "demo_backend": str(getattr(demo, "backend", "")),
                    "demo_dtype": str(getattr(demo, "dtype", "")),
                    "als_params": [
                        int(getattr(als, "factors", -1)),
                        float(getattr(als, "alpha", -1.0)),
                        float(getattr(als, "regularization", -1.0)),
                        int(getattr(als, "iterations", -1)),
                        int(getattr(als, "random_state", -1)),
                    ],
                    "ccf_params": [
                        int(getattr(cluster_cf, "clusters", -1)),
                        float(getattr(cluster_cf, "shrinkage", -1.0)),
                        int(getattr(cluster_cf, "random_state", -1)),
                    ],
                    "code_version": PACKAGE_VERSION,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        chunk_frames: list[pd.DataFrame] = []
        fresh_chunks = 0
        t0 = time.perf_counter()

        for c_idx in range(n_chunks):
            s = c_idx * c_sz
            e = min(n_total, s + c_sz)
            ckpt_p = (chunk_checkpoint_dir / f"hprr_chunk_{c_idx:06d}.pkl") if chunk_checkpoint_dir is not None else None
            meta_p = (chunk_checkpoint_dir / f"hprr_chunk_{c_idx:06d}.meta.json") if chunk_checkpoint_dir is not None else None
            loaded_chunk = None
            if ckpt_p is not None and meta_p is not None and ckpt_p.is_file() and meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    raw = ckpt_p.read_bytes()
                    if meta.get("signature") == sig and hashlib.sha256(raw).hexdigest() == meta.get("sha256"):
                        import pickle

                        loaded_chunk = pickle.loads(raw)
                except Exception:
                    loaded_chunk = None

            if loaded_chunk is not None:
                chunk_frames.append(loaded_chunk)
                continue

            if interrupt_after_chunks is not None and fresh_chunks >= int(interrupt_after_chunks):
                raise FeatureBatchInterruptedError(
                    f"Controlled interruption after {fresh_chunks} fresh HPRR feature chunks (total={n_chunks})."
                )

            demo.prime_cache(np.unique(u_s[s:e]))
            sub_df = _build_hprr_feature_slice_vectorized(
                u_s[s:e],
                j_s[s:e],
                rid_s[s:e],
                bundle,
                cluster_cf,
                als,
                seg_pop,
                demo,
                prod_pop,
                user_train_cnt,
                age_col,
                sen_col,
                include_interactions,
            )
            if ckpt_p is not None and meta_p is not None:
                import pickle
                from .persistent_cache import atomic_write_bytes, atomic_write_json_file

                raw = pickle.dumps(sub_df, protocol=pickle.HIGHEST_PROTOCOL)
                atomic_write_bytes(ckpt_p, raw)
                atomic_write_json_file(
                    meta_p,
                    {
                        "chunk_idx": c_idx,
                        "signature": sig,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "n_rows": len(sub_df),
                    },
                )
            chunk_frames.append(sub_df)
            fresh_chunks += 1
            if telemetry is not None:
                elapsed = time.perf_counter() - t0
                telemetry.emit(
                    substep="build_hprr_feature_chunks",
                    origin_date=bundle.origin_date,
                    blocks_completed=c_idx + 1,
                    blocks_total=n_chunks,
                    elapsed_seconds=elapsed,
                    throughput_per_sec=e / max(elapsed, 1e-6),
                )
        feat_df = pd.concat(chunk_frames, ignore_index=True)

    forbidden = FORBIDDEN_POLICY_FEATURES & set(feat_df.columns)
    if forbidden:
        raise RuntimeError(f"Forbidden policy features found in HPRR features: {forbidden}")
    return feat_df


def build_multi_origin_feature_frame(
    supervised_pairs: pd.DataFrame,
    supervised_bundles: dict[int, AsOfBundle],
    cfg: HPRRConfig,
    aux_cache: AuxiliaryModelCache | None = None,
    *,
    chunk_size: int | None = None,
    interrupt_after_chunks: int | None = None,
) -> pd.DataFrame:
    """Assemble features across multiple mature origins using each origin's own as-of signals (M04-07)."""
    cache = aux_cache if aux_cache is not None else AuxiliaryModelCache()
    frames = []
    for orig, grp in supervised_pairs.groupby("origin_date", sort=True):
        b = supervised_bundles[int(orig)]
        frames.append(
            cache.get_or_build_feature_frame(
                grp,
                b,
                cfg,
                include_interactions=cfg.include_user_product_interactions,
                chunk_size=chunk_size,
                interrupt_after_chunks=interrupt_after_chunks,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _normalize_supervised_bundles(
    aux_bundle: AsOfBundle,
    supervised_bundle: AsOfBundle | None,
    supervised_bundles: dict[int, AsOfBundle] | None,
) -> dict[int, AsOfBundle]:
    if supervised_bundles is not None:
        return {int(k): v for k, v in supervised_bundles.items()}
    if supervised_bundle is not None:
        return {int(supervised_bundle.origin_date): supervised_bundle}
    return {int(aux_bundle.origin_date): aux_bundle}


def _build_batch_inference_feature_matrix(
    user_indices: np.ndarray,
    bundle: AsOfBundle,
    aux_models: dict,
    feature_names: list[str],
    *,
    include_interactions: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Vectorized (Q * P, F) inference feature assembly eliminating per-user DataFrame loops (Phase C)."""
    u_arr = np.asarray(user_indices, dtype=np.int64)
    n_q = len(u_arr)
    n_p = len(bundle.product_ids)

    c_cf = normalize_scores_batch(aux_models["cluster_item_cf"].score_batch(u_arr))
    c_als = normalize_scores_batch(aux_models["als"].score_batch(u_arr))
    c_seg = normalize_scores_batch(aux_models["segment_popularity"].score_batch(u_arr))
    c_dem = normalize_scores_batch(aux_models["demographic"].score_batch(u_arr))
    aux_norm = {
        "cluster_item_cf_score": c_cf,
        "als_score": c_als,
        "segment_popularity_score": c_seg,
        "demographic_neighbor_propensity_score": c_dem,
    }

    prod_pop, user_train_cnt, age_col, sen_col = bundle.cached_hprr_static_arrays()
    feat_grids: dict[str, np.ndarray] = {
        "cluster_item_cf_score": c_cf,
        "als_score": c_als,
        "segment_popularity_score": c_seg,
        "demographic_neighbor_propensity_score": c_dem,
        "product_popularity": np.broadcast_to(prod_pop[None, :], (n_q, n_p)),
        "customer_training_product_count": np.broadcast_to(user_train_cnt[u_arr, None], (n_q, n_p)),
        "age": np.broadcast_to(age_col[u_arr, None], (n_q, n_p)),
        "seniority_months": np.broadcast_to(sen_col[u_arr, None], (n_q, n_p)),
    }
    if include_interactions:
        for u_col, i_col in INTERACTION_FEATURE_PAIRS:
            name = f"{u_col}__x__{i_col}"
            if name in feature_names:
                uv = feat_grids[u_col]
                iv = feat_grids[i_col]
                feat_grids[name] = np.where(np.isfinite(uv) & np.isfinite(iv), uv * iv, np.nan)

    x_mat = np.empty((n_q * n_p, len(feature_names)), dtype=np.float64)
    for col_idx, fname in enumerate(feature_names):
        x_mat[:, col_idx] = feat_grids[fname].reshape(-1)
    return x_mat, aux_norm


class RevisedHPRRModel:
    """Hardened HPRR with maturity enforcement, zero silent fallback, multi-origin fitting, and vectorized inference."""

    name = "hprr_revised"

    def __init__(self, config: HPRRConfig = HPRRConfig()):
        self.config = config
        self.training_status_: str = "UNFITTED"

    def fit(
        self,
        aux_bundle: AsOfBundle,
        supervised_pairs: pd.DataFrame | None = None,
        supervised_bundle: AsOfBundle | None = None,
        supervised_bundles: dict[int, AsOfBundle] | None = None,
        strict_corrected_mode: bool = True,
        aux_cache: AuxiliaryModelCache | None = None,
        feature_chunk_size: int | None = None,
    ) -> "RevisedHPRRModel":
        aux_bundle.assert_no_future_leakage()
        self.aux_bundle_ = aux_bundle
        self.n_items_ = len(aux_bundle.product_ids)
        cache = aux_cache if aux_cache is not None else AuxiliaryModelCache()
        self.aux_models_ = cache.get_or_fit(aux_bundle, self.config)

        if self.config.mode == "auxiliary_only":
            self.is_auxiliary_only_ = True
            self.feature_names_ = []
            self.training_status_ = "TRAINED_AUXILIARY_ONLY"
            return self

        # M04-02 fix: NO silent fallback in 'full' or 'logistic_only'!
        if supervised_pairs is None or supervised_pairs.empty:
            self.training_status_ = "NOT_TRAINABLE"
            raise NotTrainableError(
                f"HPRR mode='{self.config.mode}' requires non-empty supervised_pairs; silent fallback is prohibited."
            )
        if supervised_pairs["label"].nunique() < 2:
            self.training_status_ = "NOT_TRAINABLE"
            raise NotTrainableError(
                f"HPRR mode='{self.config.mode}' requires both positive and negative labels; silent fallback is prohibited."
            )

        # M04-01 & M04-07 fix: validate temporal maturity & alignment BEFORE any fit!
        sup_map = _normalize_supervised_bundles(aux_bundle, supervised_bundle, supervised_bundles)
        self.supervised_validation_ = validate_supervised_inputs(
            fit_cutoff_date=aux_bundle.origin_date,
            pairs_df=supervised_pairs,
            supervised_bundles=sup_map,
            inference_product_ids=aux_bundle.product_ids,
            strict_corrected_mode=strict_corrected_mode,
        )

        feat_df = build_multi_origin_feature_frame(
            supervised_pairs,
            sup_map,
            self.config,
            aux_cache=cache,
            chunk_size=feature_chunk_size,
        )
        merged = join_features_and_labels_by_row_id(supervised_pairs, feat_df)

        candidate_cols = list(BASE_RELEVANCE_FEATURES)
        if self.config.include_user_product_interactions:
            candidate_cols.extend(f"{a}__x__{b}" for a, b in INTERACTION_FEATURE_PAIRS)

        drop_set = set(self.config.drop_features)
        self.feature_names_ = [
            c
            for c in candidate_cols
            if c not in drop_set and not any(c.startswith(f"{d}__x__") or c.endswith(f"__x__{d}") for d in drop_set)
        ]
        if not self.feature_names_:
            raise ValueError("No features remaining after drop_features ablation.")

        x_df = merged[self.feature_names_].apply(pd.to_numeric, errors="coerce")
        # M04C-NEW-02 fix: fallback to bundle transformer medians for profile cols before 0.0
        raw_meds = x_df.median(numeric_only=True)
        for col in self.feature_names_:
            if pd.isna(raw_meds.get(col, np.nan)):
                raw_meds[col] = float(aux_bundle.transformer.medians_.get(col, 0.0))
        self.medians_ = raw_meds.fillna(0.0)
        self._medians_vec_ = np.asarray([float(self.medians_[c]) for c in self.feature_names_], dtype=np.float64)
        x_mat = x_df.fillna(self.medians_).to_numpy(dtype=np.float64)

        self.scaler_: StandardScaler | None = None
        if self.config.standardize_features:
            self.scaler_ = StandardScaler()
            x_mat = self.scaler_.fit_transform(x_mat)

        y = merged["label"].to_numpy(dtype=np.int64)
        sw = merged["sample_weight"].to_numpy(dtype=np.float64) if "sample_weight" in merged.columns else None

        self.logistic_ = LogisticRegression(
            C=float(self.config.logistic_C),
            class_weight=self.config.class_weight,
            solver="lbfgs",
            max_iter=1000,
            random_state=self.config.random_state,
        )
        self.logistic_.fit(x_mat, y, sample_weight=sw)
        self.is_auxiliary_only_ = False
        self.training_status_ = "TRAINED"
        self.training_origins_ = self.supervised_validation_["origins"]
        return self

    def _combine_auxiliary_batch(self, aux_norm: dict[str, np.ndarray], n_q: int) -> np.ndarray:
        weights = {
            "cluster_item_cf_score": 0.35,
            "als_score": 0.30,
            "segment_popularity_score": 0.20,
            "demographic_neighbor_propensity_score": 0.15,
        }
        drop_set = set(self.config.drop_features)
        active = {k: w for k, w in weights.items() if k not in drop_set}
        total_w = sum(active.values())
        if total_w <= 0.0:
            return np.zeros((n_q, self.n_items_), dtype=np.float64)
        out = np.zeros((n_q, self.n_items_), dtype=np.float64)
        for k, w in active.items():
            out += (w / total_w) * aux_norm[k]
        return out

    def auxiliary_scores(self, user_idx: int) -> np.ndarray:
        weights = {
            "cluster_item_cf_score": (0.35, self.aux_models_["cluster_item_cf"]),
            "als_score": (0.30, self.aux_models_["als"]),
            "segment_popularity_score": (0.20, self.aux_models_["segment_popularity"]),
            "demographic_neighbor_propensity_score": (0.15, self.aux_models_["demographic"]),
        }
        drop_set = set(self.config.drop_features)
        active = {k: v for k, v in weights.items() if k not in drop_set}
        total_w = sum(w for w, _ in active.values())
        if total_w <= 0.0:
            return np.zeros(self.n_items_, dtype=np.float64)
        out = np.zeros(self.n_items_, dtype=np.float64)
        for _, (w, model) in active.items():
            out += (w / total_w) * normalize_scores(model.score_user(int(user_idx)))
        return out

    def score_user(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int64))[0]

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        """Vectorized batch scoring eliminating O(Q * N) per-user DataFrame rebuilds (Phase C)."""
        u_arr = np.asarray(user_indices, dtype=np.int64)
        n_q = len(u_arr)
        if n_q == 0:
            return np.empty((0, self.n_items_), dtype=np.float64)
        self.aux_bundle_.assert_no_future_leakage()
        if np.any(u_arr < 0) or np.any(u_arr >= len(self.aux_bundle_.customer_ids)):
            raise ValueError("Out-of-bounds user_idx in score_batch.")

        if self.is_auxiliary_only_:
            aux_norm = {
                "cluster_item_cf_score": normalize_scores_batch(self.aux_models_["cluster_item_cf"].score_batch(u_arr)),
                "als_score": normalize_scores_batch(self.aux_models_["als"].score_batch(u_arr)),
                "segment_popularity_score": normalize_scores_batch(self.aux_models_["segment_popularity"].score_batch(u_arr)),
                "demographic_neighbor_propensity_score": normalize_scores_batch(self.aux_models_["demographic"].score_batch(u_arr)),
            }
            return self._combine_auxiliary_batch(aux_norm, n_q)

        x_mat, aux_norm = _build_batch_inference_feature_matrix(
            u_arr,
            self.aux_bundle_,
            self.aux_models_,
            self.feature_names_,
            include_interactions=self.config.include_user_product_interactions,
        )
        med_vec = getattr(self, "_medians_vec_", None)
        if med_vec is None:
            med_vec = np.asarray([float(self.medians_[c]) for c in self.feature_names_], dtype=np.float64)
        nan_mask = np.isnan(x_mat)
        if nan_mask.any():
            x_mat = np.where(nan_mask, med_vec[None, :], x_mat)
        if self.scaler_ is not None:
            x_mat = self.scaler_.transform(x_mat)

        probs = self.logistic_.predict_proba(x_mat)[:, 1].reshape(n_q, self.n_items_)
        probs_norm = normalize_scores_batch(probs)
        if self.config.mode == "logistic_only" or self.config.auxiliary_weight == 0.0:
            return probs_norm
        aux_s = self._combine_auxiliary_batch(aux_norm, n_q)
        aw = float(self.config.auxiliary_weight)
        return (1.0 - aw) * probs_norm + aw * aux_s


class GradientBoostingRanker:
    """Tabular GBDT baseline (CPU HistGradientBoostingClassifier + optional XGBoost/LightGBM GPU)."""

    name = "gradient_boosting"

    def __init__(
        self,
        backend: Literal["hist_gbdt", "xgboost_cpu", "xgboost_gpu", "lightgbm_cpu", "lightgbm_gpu"] = "hist_gbdt",
        max_iter: int = 100,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 15,
        l2_regularization: float = 0.0,
        random_state: int = 42,
    ):
        self.backend = backend
        self.execution_device = "gpu" if backend.endswith("_gpu") else "cpu"
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.l2_regularization = float(l2_regularization)
        self.random_state = int(random_state)
        self.training_status_ = "UNFITTED"

    def _build_estimator(self):
        if self.backend == "hist_gbdt":
            return HistGradientBoostingClassifier(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                l2_regularization=self.l2_regularization,
                random_state=self.random_state,
            )
        if self.backend in ("xgboost_cpu", "xgboost_gpu"):
            if importlib.util.find_spec("xgboost") is None:
                raise ImportError("xgboost is not installed in this environment.")
            import xgboost as xgb

            return xgb.XGBClassifier(
                n_estimators=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaves=self.max_leaf_nodes,
                reg_lambda=self.l2_regularization,
                tree_method="hist",
                device="cuda" if self.backend == "xgboost_gpu" else "cpu",
                random_state=self.random_state,
            )
        if self.backend in ("lightgbm_cpu", "lightgbm_gpu"):
            if importlib.util.find_spec("lightgbm") is None:
                raise ImportError("lightgbm is not installed in this environment.")
            import lightgbm as lgb

            return lgb.LGBMClassifier(
                n_estimators=self.max_iter,
                learning_rate=self.learning_rate,
                num_leaves=self.max_leaf_nodes,
                reg_lambda=self.l2_regularization,
                device_type="gpu" if self.backend == "lightgbm_gpu" else "cpu",
                random_state=self.random_state,
                verbose=-1,
            )
        raise ValueError(f"Unsupported backend: {self.backend}")

    def fit(
        self,
        aux_bundle: AsOfBundle,
        supervised_pairs: pd.DataFrame,
        supervised_bundle: AsOfBundle | None = None,
        supervised_bundles: dict[int, AsOfBundle] | None = None,
        hprr_aux_config: HPRRConfig | None = None,
        aux_cache: AuxiliaryModelCache | None = None,
        strict_corrected_mode: bool = True,
        feature_chunk_size: int | None = None,
    ) -> "GradientBoostingRanker":
        aux_bundle.assert_no_future_leakage()
        if supervised_pairs is None or supervised_pairs.empty or supervised_pairs["label"].nunique() < 2:
            self.training_status_ = "NOT_TRAINABLE"
            raise NotTrainableError("GradientBoostingRanker requires non-empty two-class supervised_pairs.")

        sup_map = _normalize_supervised_bundles(aux_bundle, supervised_bundle, supervised_bundles)
        self.supervised_validation_ = validate_supervised_inputs(
            fit_cutoff_date=aux_bundle.origin_date,
            pairs_df=supervised_pairs,
            supervised_bundles=sup_map,
            inference_product_ids=aux_bundle.product_ids,
            strict_corrected_mode=strict_corrected_mode,
        )

        aux_cfg = hprr_aux_config if hprr_aux_config is not None else HPRRConfig(random_state=self.random_state)
        cache = aux_cache if aux_cache is not None else AuxiliaryModelCache()
        self.aux_bundle_ = aux_bundle
        self.aux_models_ = cache.get_or_fit(aux_bundle, aux_cfg)
        self.n_items_ = len(aux_bundle.product_ids)
        self.feature_names_ = list(BASE_RELEVANCE_FEATURES)

        feat_df = build_multi_origin_feature_frame(
            supervised_pairs,
            sup_map,
            replace(aux_cfg, include_user_product_interactions=False),
            aux_cache=cache,
            chunk_size=feature_chunk_size,
        )
        merged = join_features_and_labels_by_row_id(supervised_pairs, feat_df)
        x_mat = merged[self.feature_names_].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        y = merged["label"].to_numpy(dtype=np.int64)
        sw = merged["sample_weight"].to_numpy(dtype=np.float64) if "sample_weight" in merged.columns else None

        self.model_ = self._build_estimator()
        self.model_.fit(x_mat, y, sample_weight=sw)
        self.training_status_ = "TRAINED"
        self.training_origins_ = self.supervised_validation_["origins"]
        return self

    def score_user(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int64))[0]

    def score_batch(self, user_indices: np.ndarray) -> np.ndarray:
        """Vectorized batch GBDT scoring eliminating O(Q * N) per-user DataFrame rebuilds (Phase C)."""
        u_arr = np.asarray(user_indices, dtype=np.int64)
        n_q = len(u_arr)
        if n_q == 0:
            return np.empty((0, self.n_items_), dtype=np.float64)
        self.aux_bundle_.assert_no_future_leakage()
        if np.any(u_arr < 0) or np.any(u_arr >= len(self.aux_bundle_.customer_ids)):
            raise ValueError("Out-of-bounds user_idx in score_batch.")
        x_mat, _ = _build_batch_inference_feature_matrix(
            u_arr,
            self.aux_bundle_,
            self.aux_models_,
            self.feature_names_,
            include_interactions=False,
        )
        return self.model_.predict_proba(x_mat)[:, 1].reshape(n_q, self.n_items_).astype(np.float64)


def build_calendar_multihot_sequences(
    bundle: AsOfBundle,
    user_indices: np.ndarray,
    max_history_months: int = 6,
    min_history_months: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct continuous monthly calendar multi-hot sequences with observation & padding masks (M04-04).

    Guarantees:
    - Zero-acquisition months are NEVER dropped from the temporal calendar.
    - Each step carries (P multi-hot acquisition bits + 1 observed_in_month channel).
    - step_mask[u, t] = 1.0 if calendar slot t is within the bundle's active window and
      on/after the customer's first observation; 0.0 for left-padding slots.
    - Returns (seq_features [N, T, P+1], step_mask [N, T], effective_observed_months [N], qualifies [N]).
    """
    bundle.assert_no_future_leakage()
    cal = bundle.calendar_months
    t_window = int(max_history_months)
    n_items = len(bundle.product_ids)
    qs = np.asarray(user_indices, dtype=np.int64)
    n_q = len(qs)

    selected_dates = cal[-t_window:]
    n_avail = len(selected_dates)
    pad_left = t_window - n_avail  # Explicit left-padding when calendar < max_history_months

    seq = np.zeros((n_q, t_window, n_items + 1), dtype=np.float32)
    step_mask = np.zeros((n_q, t_window), dtype=np.float32)

    cal_start_idx = len(cal) - n_avail
    obs_slice = bundle.observed_months_mask[qs, cal_start_idx:]  # (n_q, n_avail) bool

    # Track whether user has already appeared at or before each calendar step
    first_seen_in_window = np.cumsum(obs_slice.astype(np.int32), axis=1) > 0
    seen_before_window = (
        bundle.observed_months_mask[qs, :cal_start_idx].any(axis=1)[:, None]
        if cal_start_idx > 0
        else np.zeros((n_q, 1), dtype=bool)
    )
    active_steps = first_seen_in_window | seen_before_window

    for local_t, d_int in enumerate(selected_dates):
        out_t = pad_left + local_t
        basket = bundle.monthly_acquisition_baskets[d_int]
        seq[:, out_t, :n_items] = basket[qs].toarray().astype(np.float32)
        seq[:, out_t, n_items] = obs_slice[:, local_t].astype(np.float32)
        step_mask[:, out_t] = active_steps[:, local_t].astype(np.float32)

    eff_obs = bundle.months_observed_count[qs].astype(np.int32)
    # Transition months available in calendar (excluding first month of panel which has 0 transitions)
    n_cal_trans_months = max(0, len(cal) - 1)
    qualifies = (eff_obs >= int(min_history_months)) & (n_cal_trans_months >= max(1, int(min_history_months) - 1))
    return seq, step_mask, eff_obs, qualifies


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class _NumpyMaskedGRU:
    """Exact single-layer masked GRU with embedding projection, analytical BPTT, and Adam.

    Matches _TorchMaskedBasketGRU architecturally (Linear(in_dim -> emb_dim) + ReLU +
    masked GRUCell(emb_dim -> hidden_dim) + Linear(hidden_dim -> out_dim)) and uses
    masked recurrence h_t = m_t * h_new + (1 - m_t) * h_{t-1}, guaranteeing strict
    invariance to arbitrary values in padded (m_t == 0) slots.
    """

    def __init__(self, in_dim: int, emb_dim: int, hidden_dim: int, out_dim: int, seed: int = 42):
        rng = np.random.default_rng(int(seed))
        s_in = 1.0 / np.sqrt(max(1, in_dim))
        s_emb = 1.0 / np.sqrt(max(1, emb_dim))
        s_h = 1.0 / np.sqrt(max(1, hidden_dim))
        self.params = {
            "Wemb": rng.normal(0, s_in, (in_dim, emb_dim)).astype(np.float64),
            "bemb": np.zeros(emb_dim, dtype=np.float64),
            "Wz": rng.normal(0, s_emb, (emb_dim, hidden_dim)).astype(np.float64),
            "Uz": rng.normal(0, s_h, (hidden_dim, hidden_dim)).astype(np.float64),
            "bz": np.zeros(hidden_dim, dtype=np.float64),
            "Wr": rng.normal(0, s_emb, (emb_dim, hidden_dim)).astype(np.float64),
            "Ur": rng.normal(0, s_h, (hidden_dim, hidden_dim)).astype(np.float64),
            "br": np.zeros(hidden_dim, dtype=np.float64),
            "Wh": rng.normal(0, s_emb, (emb_dim, hidden_dim)).astype(np.float64),
            "Uh": rng.normal(0, s_h, (hidden_dim, hidden_dim)).astype(np.float64),
            "bh": np.zeros(hidden_dim, dtype=np.float64),
            "Wo": rng.normal(0, s_h, (hidden_dim, out_dim)).astype(np.float64),
            "bo": np.zeros(out_dim, dtype=np.float64),
        }
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.n_parameters = int(sum(v.size for v in self.params.values()))
        self.m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_t = 0

    def forward(self, x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[dict], np.ndarray]:
        bsz, seq_len, _ = x.shape
        h = np.zeros((bsz, self.hidden_dim), dtype=np.float64)
        p = self.params
        cache = []
        for t in range(seq_len):
            xt = x[:, t, :].astype(np.float64)
            mt = mask[:, t : t + 1].astype(np.float64)
            pre_emb = xt @ p["Wemb"] + p["bemb"]
            emb = np.maximum(0.0, pre_emb)
            z = _sigmoid(emb @ p["Wz"] + h @ p["Uz"] + p["bz"])
            r = _sigmoid(emb @ p["Wr"] + h @ p["Ur"] + p["br"])
            rh = r * h
            h_tilde = np.tanh(emb @ p["Wh"] + rh @ p["Uh"] + p["bh"])
            h_cand = (1.0 - z) * h + z * h_tilde
            h_next = mt * h_cand + (1.0 - mt) * h
            cache.append(
                {
                    "xt": xt,
                    "pre_emb": pre_emb,
                    "emb": emb,
                    "mt": mt,
                    "h_prev": h,
                    "z": z,
                    "r": r,
                    "rh": rh,
                    "h_tilde": h_tilde,
                }
            )
            h = h_next
        logits = h @ p["Wo"] + p["bo"]
        return logits, cache, h

    def loss_and_grads(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        targets: np.ndarray,
        elig_mask: np.ndarray,
        weight_decay: float = 0.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        logits, cache, h_final = self.forward(x, mask)
        y = targets.astype(np.float64)
        em = elig_mask.astype(np.float64)
        probs = _sigmoid(logits)
        eps = 1e-12
        bce = -(y * np.log(np.clip(probs, eps, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - probs, eps, 1.0))) * em
        denom = max(1.0, float(em.sum()))
        loss = float(bce.sum() / denom)
        p = self.params
        if weight_decay > 0.0:
            loss += 0.5 * weight_decay * sum(float(np.sum(v * v)) for k, v in p.items() if k.startswith(("W", "U")))

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dlogits = ((probs - y) * em) / denom
        grads["Wo"] = h_final.T @ dlogits
        grads["bo"] = dlogits.sum(axis=0)
        dh = dlogits @ p["Wo"].T

        for st in reversed(cache):
            xt = st["xt"]
            pre_emb = st["pre_emb"]
            emb = st["emb"]
            mt = st["mt"]
            h_prev = st["h_prev"]
            z = st["z"]
            r = st["r"]
            rh = st["rh"]
            h_tilde = st["h_tilde"]

            dh_cand = dh * mt
            dh_skip = dh * (1.0 - mt)

            dh_tilde = dh_cand * z
            dz = dh_cand * (h_tilde - h_prev)
            dh_from_cand = dh_cand * (1.0 - z)

            da_h = dh_tilde * (1.0 - h_tilde * h_tilde)
            grads["Wh"] += emb.T @ da_h
            grads["Uh"] += rh.T @ da_h
            grads["bh"] += da_h.sum(axis=0)
            drh = da_h @ p["Uh"].T
            dr = drh * h_prev
            dh_from_r = drh * r

            da_r = dr * r * (1.0 - r)
            grads["Wr"] += emb.T @ da_r
            grads["Ur"] += h_prev.T @ da_r
            grads["br"] += da_r.sum(axis=0)
            dh_from_ur = da_r @ p["Ur"].T

            da_z = dz * z * (1.0 - z)
            grads["Wz"] += emb.T @ da_z
            grads["Uz"] += h_prev.T @ da_z
            grads["bz"] += da_z.sum(axis=0)
            dh_from_uz = da_z @ p["Uz"].T

            demb = da_h @ p["Wh"].T + da_r @ p["Wr"].T + da_z @ p["Wz"].T
            dpre_emb = demb * (pre_emb > 0.0).astype(np.float64)
            grads["Wemb"] += xt.T @ dpre_emb
            grads["bemb"] += dpre_emb.sum(axis=0)

            dh = dh_skip + dh_from_cand + dh_from_r + dh_from_ur + dh_from_uz

        if weight_decay > 0.0:
            for k in p:
                if k.startswith(("W", "U")):
                    grads[k] += weight_decay * p[k]
        return loss, grads

    def step_adam(self, grads: dict[str, np.ndarray], lr: float = 0.01) -> None:
        self.step_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            self.m_adam[k] = b1 * self.m_adam[k] + (1.0 - b1) * g
            self.v_adam[k] = b2 * self.v_adam[k] + (1.0 - b2) * (g * g)
            m_hat = self.m_adam[k] / (1.0 - b1 ** self.step_t)
            v_hat = self.v_adam[k] / (1.0 - b2 ** self.step_t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


class SequentialGRURanker:
    """Conditional masked monthly multi-hot GRU supporting Option C short sequences (M04-04)."""

    name = "sequential_gru"

    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        learning_rate: float = 0.003,
        weight_decay: float = 0.0,
        max_epochs: int = 30,
        batch_size: int = 512,
        min_history_months: int = 2,   # Option C allows studying 1-2m sequences at 2015-07-28; 3 at outer cutoffs
        max_history_months: int = 6,
        random_state: int = 42,
        backend: Literal["auto", "pytorch", "numpy_reference"] = "auto",
        device: Literal["cpu", "cuda"] = "cpu",
    ):
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.max_epochs = int(max_epochs)
        self.batch_size = int(batch_size)
        self.min_history_months = int(min_history_months)
        self.max_history_months = int(max_history_months)
        self.random_state = int(random_state)
        self.backend = backend
        self.device = device
        self.training_status_ = "UNFITTED"

    @staticmethod
    def torch_available() -> bool:
        return importlib.util.find_spec("torch") is not None

    def _resolve_backend(self) -> str:
        if self.backend == "pytorch":
            if not self.torch_available():
                raise ImportError("PyTorch requested for SequentialGRURanker but not installed.")
            return "pytorch"
        if self.backend == "numpy_reference":
            return "numpy_reference"
        return "pytorch" if self.torch_available() else "numpy_reference"

    def fit(
        self,
        inference_bundle: AsOfBundle,
        train_origins: list[tuple[AsOfBundle, HorizonOutcomes]],
    ) -> "SequentialGRURanker":
        """Train masked GRU across one or more strictly mature training origins (M04-01, M04-04, M04-07)."""
        inference_bundle.assert_no_future_leakage()
        self.inference_bundle_ = inference_bundle
        self.fallback_model_ = GlobalPopularityModel().fit(inference_bundle)
        self.n_items_ = len(inference_bundle.product_ids)
        fit_cutoff = inference_bundle.origin_date

        if not train_origins:
            self.training_status_ = "NOT_TRAINABLE"
            raise NotTrainableError("SequentialGRURanker requires at least one mature training origin.")

        seq_list, mask_list, tgt_list, elig_list = [], [], [], []
        for b, o in train_origins:
            b.assert_no_future_leakage()
            if b.origin_date != o.origin_date:
                raise ValueError("GRU train origin bundle/outcomes date mismatch.")
            h_end = int(o.horizon_dates[-1])
            if b.origin_date > fit_cutoff or h_end > fit_cutoff:
                raise TemporalLeakageError(
                    f"Immature GRU training origin {b.origin_date} (horizon_end={h_end}) > fit_cutoff={fit_cutoff}."
                )
            if b.product_ids != inference_bundle.product_ids:
                raise ValueError("Product catalog mismatch in GRU training origin.")

            all_u = np.arange(len(b.customer_ids), dtype=np.int64)
            seqs, step_masks, _, qualifies = build_calendar_multihot_sequences(
                b, all_u, max_history_months=self.max_history_months, min_history_months=self.min_history_months
            )
            valid = qualifies & o.uncensored_mask & b.exact_snapshot_mask & b.eligible_candidates.any(axis=1)
            if valid.any():
                seq_list.append(seqs[valid])
                mask_list.append(step_masks[valid])
                tgt_list.append(o.corrected_targets[valid].astype(np.float32))
                elig_list.append(b.eligible_candidates[valid].astype(np.float32))

        if not seq_list:
            self.training_status_ = "NOT_TRAINABLE"
            raise NotTrainableError(
                f"No uncensored training users met min_history_months={self.min_history_months} across mature origins."
            )

        x_all = np.concatenate(seq_list, axis=0)
        m_all = np.concatenate(mask_list, axis=0)
        y_all = np.concatenate(tgt_list, axis=0)
        e_all = np.concatenate(elig_list, axis=0)
        self.n_trained_sequence_users_ = int(len(x_all))
        self.resolved_backend_ = self._resolve_backend()
        self.loss_history_: list[float] = []

        if self.resolved_backend_ == "numpy_reference":
            rng = np.random.default_rng(self.random_state)
            self.np_net_ = _NumpyMaskedGRU(
                x_all.shape[2], self.embedding_dim, self.hidden_dim, self.n_items_, seed=self.random_state
            )
            self.n_parameters_ = self.np_net_.n_parameters
            n_s = len(x_all)
            for _ in range(self.max_epochs):
                perm = rng.permutation(n_s)
                epoch_losses = []
                for start in range(0, n_s, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    loss, grads = self.np_net_.loss_and_grads(
                        x_all[idx], m_all[idx], y_all[idx], e_all[idx], weight_decay=self.weight_decay
                    )
                    self.np_net_.step_adam(grads, lr=self.learning_rate)
                    epoch_losses.append(loss)
                self.loss_history_.append(float(np.mean(epoch_losses)))
            self.torch_net_ = None
            self.training_status_ = "TRAINED"
            return self

        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for SequentialGRURanker but unavailable.")
            torch.cuda.manual_seed_all(self.random_state)
            torch.backends.cuda.matmul.allow_tf32 = False

        class _TorchMaskedBasketGRU(nn.Module):
            def __init__(self, in_dim: int, emb_dim: int, hid_dim: int, out_dim: int):
                super().__init__()
                self.proj = nn.Linear(in_dim, emb_dim)
                self.cell = nn.GRUCell(emb_dim, hid_dim)
                self.head = nn.Linear(hid_dim, out_dim)
                self.hid_dim = hid_dim

            def forward(self, x, step_mask):
                bsz, seq_len, _ = x.shape
                h = torch.zeros(bsz, self.hid_dim, dtype=x.dtype, device=x.device)
                for t in range(seq_len):
                    mt = step_mask[:, t : t + 1]
                    emb = torch.relu(self.proj(x[:, t, :]))
                    h_new = self.cell(emb, h)
                    h = mt * h_new + (1.0 - mt) * h
                return self.head(h)

        dev = torch.device(self.device)
        net = _TorchMaskedBasketGRU(x_all.shape[2], self.embedding_dim, self.hidden_dim, self.n_items_).to(dev)
        self.n_parameters_ = int(sum(p.numel() for p in net.parameters()))
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")

        x_t = torch.as_tensor(x_all, dtype=torch.float32)
        m_t = torch.as_tensor(m_all, dtype=torch.float32)
        y_t = torch.as_tensor(y_all, dtype=torch.float32)
        e_t = torch.as_tensor(e_all, dtype=torch.float32)
        n_s = len(x_t)

        net.train()
        for _ in range(self.max_epochs):
            perm = torch.randperm(n_s)
            ep_losses = []
            for start in range(0, n_s, self.batch_size):
                idx = perm[start : start + self.batch_size]
                bx = x_t[idx].to(dev)
                bm = m_t[idx].to(dev)
                by = y_t[idx].to(dev)
                be = e_t[idx].to(dev)
                opt.zero_grad()
                logits = net(bx, bm)
                loss = (loss_fn(logits, by) * be).sum() / be.sum().clamp_min(1.0)
                loss.backward()
                opt.step()
                ep_losses.append(float(loss.item()))
            self.loss_history_.append(float(np.mean(ep_losses)))
        net.eval()
        self.torch_net_ = net
        self.np_net_ = None
        self.training_status_ = "TRAINED"
        return self

    def score_batch(self, user_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qs = np.asarray(user_indices, dtype=np.int64)
        seqs, step_masks, _, qualifies = build_calendar_multihot_sequences(
            self.inference_bundle_,
            qs,
            max_history_months=self.max_history_months,
            min_history_months=self.min_history_months,
        )
        fallback = self.fallback_model_.score_batch(qs)
        if not qualifies.any():
            return fallback, np.ones(len(qs), dtype=bool)

        out = fallback.copy()
        q_pos = np.flatnonzero(qualifies)
        if self.resolved_backend_ == "numpy_reference":
            logits, _, _ = self.np_net_.forward(seqs[q_pos], step_masks[q_pos])
            out[q_pos] = _sigmoid(logits)
            return out, ~qualifies

        import torch

        dev = torch.device(self.device)
        with torch.no_grad():
            for start in range(0, len(q_pos), self.batch_size):
                sub = q_pos[start : start + self.batch_size]
                bx = torch.as_tensor(seqs[sub], dtype=torch.float32, device=dev)
                bm = torch.as_tensor(step_masks[sub], dtype=torch.float32, device=dev)
                out[sub] = torch.sigmoid(self.torch_net_(bx, bm)).cpu().numpy().astype(np.float64)
        return out, ~qualifies
