"""Historical, corrected single-origin, and multi-origin negative sampling (Mission 04C).

Fixes applied over Mission 04:
- M04-01: Shared validate_supervised_inputs() enforcing origin_date <= fit_cutoff
  and horizon_end_date <= fit_cutoff before any supervised model fit.
- M04-07: Multi-origin sampling (sample_multi_origin_corrected_temporal) with
  globally unique row_id, explicit origin_date and customer_id alignment across origins.
- M04-08: require_exact_origin_snapshot=True by default so stale carried-forward
  ownership states are excluded from strict supervised sampling (carry-forward
  retained only as an explicitly named sensitivity policy).
- M04C-NEW-03: Optional population-aligned non-adopter negative sampling
  (include_non_adopter_negatives) to test consistency with the P3 population.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse

from .constants import (
    STATE_NOT_OWNED,
    STATE_OWNED,
    STATE_UNKNOWN,
    TemporalLeakageError,
)
from .temporal_panel import AsOfBundle, HorizonOutcomes


@dataclass(frozen=True)
class NegativeSamplingConfig:
    mode: Literal["historical_repro", "corrected_temporal"] = "corrected_temporal"
    negatives_per_positive: int = 4
    replace: bool = False
    distribution: Literal["uniform", "popularity_weighted"] = "uniform"
    popularity_exponent: float = 0.75
    max_positive_pairs: int | None = 50000
    exclude_censored_horizons: bool = True
    require_exact_origin_snapshot: bool = True         # M04-08 fix
    include_non_adopter_negatives: bool = False        # M04C-NEW-03 sensitivity arm
    non_adopter_negative_ratio: float = 0.0            # Ratio of non-adopter negatives per positive
    weighting: Literal["unit", "inverse_pair_frequency"] = "unit"
    random_state: int = 42


def supervised_pair_hash(frame: pd.DataFrame) -> str:
    cols = ["row_id", "origin_date", "user_idx", "item_idx", "label"]
    present = [c for c in cols if c in frame.columns]
    arr = frame[present].to_numpy(dtype=np.int64, copy=True)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def validate_supervised_inputs(
    fit_cutoff_date: int,
    pairs_df: pd.DataFrame,
    supervised_bundles: dict[int, AsOfBundle],
    inference_product_ids: tuple[str, ...],
    strict_corrected_mode: bool = True,
) -> dict:
    """Common pre-fit temporal maturity and alignment validator (M04-01 & M04-07).

    Must be invoked BEFORE fitting any supervised model (HPRR, Logistic, GBDT, GRU).
    """
    fit_cutoff = int(fit_cutoff_date)
    if pairs_df is None or pairs_df.empty:
        return {"n_rows": 0, "origins": [], "validated": True}

    required_cols = {"row_id", "user_idx", "item_idx", "origin_date", "horizon_end_date", "label"}
    missing = required_cols - set(pairs_df.columns)
    if missing:
        raise ValueError(f"Supervised pairs missing required columns: {sorted(missing)}")

    if pairs_df["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id detected in supervised pairs.")

    max_origin = int(pairs_df["origin_date"].max())
    max_horizon_end = int(pairs_df["horizon_end_date"].max())
    if max_origin > fit_cutoff:
        raise TemporalLeakageError(
            f"Supervised origin_date ({max_origin}) exceeds fit cutoff ({fit_cutoff})."
        )
    if max_horizon_end > fit_cutoff:
        raise TemporalLeakageError(
            f"Immature supervised labels: horizon_end_date ({max_horizon_end}) exceeds fit cutoff ({fit_cutoff})."
        )

    origins = sorted(int(o) for o in pairs_df["origin_date"].unique().tolist())
    for orig in origins:
        if orig not in supervised_bundles:
            raise ValueError(f"Missing AsOfBundle for supervised origin_date={orig}.")
        b = supervised_bundles[orig]
        b.assert_no_future_leakage()
        if b.origin_date != orig:
            raise TemporalLeakageError(
                f"Supervised bundle origin_date ({b.origin_date}) != pairs origin_date ({orig})."
            )
        if b.origin_date > fit_cutoff:
            raise TemporalLeakageError(
                f"Supervised bundle origin_date ({b.origin_date}) > fit cutoff ({fit_cutoff})."
            )
        if b.product_ids != inference_product_ids:
            raise ValueError(
                f"Product catalog mismatch between supervised origin {orig} and inference bundle."
            )

        sub = pairs_df.loc[pairs_df["origin_date"] == orig]
        u_vals = sub["user_idx"].to_numpy(dtype=np.int64)
        i_vals = sub["item_idx"].to_numpy(dtype=np.int64)
        if np.any((u_vals < 0) | (u_vals >= len(b.customer_ids))):
            raise ValueError(f"Out-of-bounds user_idx at supervised origin {orig}.")
        if np.any((i_vals < 0) | (i_vals >= len(b.product_ids))):
            raise ValueError(f"Out-of-bounds item_idx at supervised origin {orig}.")
        if "customer_id" in sub.columns:
            expected_cids = np.asarray(b.customer_ids)[u_vals]
            actual_cids = sub["customer_id"].astype(str).to_numpy()
            if not np.array_equal(expected_cids, actual_cids):
                raise ValueError(f"customer_id / user_idx alignment mismatch at origin {orig}.")

        if strict_corrected_mode:
            if "is_eligible_candidate" in sub.columns and not bool(sub["is_eligible_candidate"].all()):
                raise ValueError(f"Ineligible candidate present in strict supervised pairs at origin {orig}.")
            if "ownership_at_origin" in sub.columns:
                own_arr = sub["ownership_at_origin"].to_numpy(dtype=np.int8)
                if np.any(own_arr == STATE_OWNED):
                    raise ValueError(f"Already-owned item present in strict supervised pairs at origin {orig}.")
            # Cross-check against bundle's own candidate matrix
            if not bool(b.eligible_candidates[u_vals, i_vals].all()):
                # Only allow when bundle explicitly carries forward stale states
                if not bool(b.carried_forward_candidates[u_vals, i_vals].all()):
                    raise ValueError(f"Supervised (user, item) violates origin candidate mask at {orig}.")

    return {
        "n_rows": int(len(pairs_df)),
        "origins": origins,
        "max_origin_date": max_origin,
        "max_horizon_end_date": max_horizon_end,
        "fit_cutoff_date": fit_cutoff,
        "validated": True,
    }


def sample_historical_repro(
    train_matrix: sparse.csr_matrix,
    calibration_matrix: sparse.csr_matrix,
    config: NegativeSamplingConfig,
    origin_date: int = 20151028,
    horizon_end_date: int = 20160128,
    row_id_offset: int = 0,
    customer_ids: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_state)
    train = train_matrix.tocsr()
    cal = calibration_matrix.tocsr()
    _, n_items = train.shape
    pos_u, pos_i = cal.nonzero()
    positives = list(zip(pos_u.astype(int), pos_i.astype(int)))
    if config.max_positive_pairs is not None and len(positives) > config.max_positive_pairs:
        chosen = rng.choice(len(positives), size=config.max_positive_pairs, replace=False)
        positives = [positives[int(k)] for k in chosen]

    all_items = np.arange(n_items, dtype=int)
    rows: list[dict] = []
    row_id = int(row_id_offset)
    for u, i in positives:
        cid = customer_ids[u] if customer_ids is not None else str(u)
        rows.append(
            {
                "row_id": row_id,
                "customer_id": cid,
                "user_idx": u,
                "item_idx": i,
                "origin_date": origin_date,
                "horizon_end_date": horizon_end_date,
                "ownership_at_origin": STATE_UNKNOWN,
                "is_eligible_candidate": True,
                "label": 1,
                "followup_months": -1,
                "is_censored": False,
                "is_non_adopter_negative": False,
                "sample_weight": 1.0,
            }
        )
        row_id += 1
        seen = set(train.indices[train.indptr[u] : train.indptr[u + 1]].tolist())
        seen.update(cal.indices[cal.indptr[u] : cal.indptr[u + 1]].tolist())
        cands = np.asarray([j for j in all_items if int(j) not in seen], dtype=int)
        if len(cands) == 0:
            continue
        k = config.negatives_per_positive if config.replace else min(len(cands), config.negatives_per_positive)
        if k <= 0:
            continue
        for neg_j in rng.choice(cands, size=k, replace=config.replace):
            rows.append(
                {
                    "row_id": row_id,
                    "customer_id": cid,
                    "user_idx": u,
                    "item_idx": int(neg_j),
                    "origin_date": origin_date,
                    "horizon_end_date": horizon_end_date,
                    "ownership_at_origin": STATE_UNKNOWN,
                    "is_eligible_candidate": True,
                    "label": 0,
                    "followup_months": -1,
                    "is_censored": False,
                    "is_non_adopter_negative": False,
                    "sample_weight": 1.0,
                }
            )
            row_id += 1

    df = pd.DataFrame(rows)
    return _apply_weights(df, config.weighting)


def sample_corrected_temporal(
    bundle: AsOfBundle,
    outcomes: HorizonOutcomes,
    config: NegativeSamplingConfig,
    allowed_user_indices: np.ndarray | None = None,
    row_id_offset: int = 0,
    fit_cutoff_date: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Sample origin-specific supervised pairs enforcing exact snapshots, ownership, and maturity."""
    if outcomes.origin_date != bundle.origin_date:
        raise ValueError("AsOfBundle and HorizonOutcomes origin_date mismatch.")
    bundle.assert_no_future_leakage()

    horizon_end = int(outcomes.horizon_dates[-1])
    if fit_cutoff_date is not None and horizon_end > int(fit_cutoff_date):
        raise TemporalLeakageError(
            f"Cannot sample immature origin {bundle.origin_date}: horizon_end {horizon_end} > fit_cutoff {fit_cutoff_date}."
        )

    rng = np.random.default_rng(config.random_state)
    n_users, n_items = bundle.ownership_state.shape
    user_mask = np.ones(n_users, dtype=bool)
    if allowed_user_indices is not None:
        user_mask[:] = False
        user_mask[np.asarray(allowed_user_indices, dtype=int)] = True
    # M04-08 fix: exclude stale snapshots unless sensitivity policy explicitly allows carry-forward
    stale_excluded = 0
    if config.require_exact_origin_snapshot:
        stale_excluded = int((user_mask & ~bundle.exact_snapshot_mask).sum())
        user_mask &= bundle.exact_snapshot_mask
    if config.exclude_censored_horizons:
        user_mask &= ~outcomes.censored_mask

    cand_matrix = bundle.eligible_candidates if config.require_exact_origin_snapshot else bundle.carried_forward_candidates
    valid_pos_mat = (outcomes.raw_acquisitions & cand_matrix) & user_mask[:, None]
    pos_u, pos_i = np.nonzero(valid_pos_mat)
    positives = list(zip(pos_u.astype(int), pos_i.astype(int)))
    total_available_positives = len(positives)

    if config.max_positive_pairs is not None and len(positives) > config.max_positive_pairs:
        chosen = rng.choice(len(positives), size=config.max_positive_pairs, replace=False)
        positives = [positives[int(k)] for k in chosen]

    if config.distribution == "popularity_weighted":
        raw_pop = np.asarray(bundle.interaction_matrix.sum(axis=0)).ravel().astype(np.float64) + 1.0
        item_weights = np.power(raw_pop, float(config.popularity_exponent))
    else:
        item_weights = np.ones(n_items, dtype=np.float64)

    rows: list[dict] = []
    row_id = int(row_id_offset)
    reduced_pools = 0
    zero_pools = 0
    neg_per_pos_counts: dict[int, int] = {}

    for u, i in positives:
        own_state = int(bundle.ownership_state[u, i])
        if own_state == STATE_OWNED:
            raise AssertionError("Positive candidate cannot be OWNED at origin.")
        cid = bundle.customer_ids[u]
        rows.append(
            {
                "row_id": row_id,
                "customer_id": cid,
                "user_idx": u,
                "item_idx": i,
                "origin_date": bundle.origin_date,
                "horizon_end_date": horizon_end,
                "ownership_at_origin": own_state,
                "is_eligible_candidate": bool(cand_matrix[u, i]),
                "label": 1,
                "followup_months": int(outcomes.followup_months_observed[u]),
                "is_censored": bool(outcomes.censored_mask[u]),
                "is_non_adopter_negative": False,
                "sample_weight": 1.0,
            }
        )
        row_id += 1

        neg_pool_mask = cand_matrix[u] & (~outcomes.corrected_targets[u]) & (~outcomes.raw_acquisitions[u])
        neg_cands = np.flatnonzero(neg_pool_mask)
        if len(neg_cands) == 0:
            zero_pools += 1
            neg_per_pos_counts[0] = neg_per_pos_counts.get(0, 0) + 1
            continue
        k = config.negatives_per_positive if config.replace else min(len(neg_cands), config.negatives_per_positive)
        if k < config.negatives_per_positive:
            reduced_pools += 1
        neg_per_pos_counts[k] = neg_per_pos_counts.get(k, 0) + 1
        if k <= 0:
            continue

        if config.distribution == "popularity_weighted":
            probs = item_weights[neg_cands]
            probs = probs / probs.sum()
            sampled_negs = rng.choice(neg_cands, size=k, replace=config.replace, p=probs)
        else:
            sampled_negs = rng.choice(neg_cands, size=k, replace=config.replace)

        for neg_j in sampled_negs:
            nj = int(neg_j)
            n_own = int(bundle.ownership_state[u, nj])
            if n_own == STATE_OWNED:
                raise AssertionError("Negative candidate cannot be OWNED at origin.")
            rows.append(
                {
                    "row_id": row_id,
                    "customer_id": cid,
                    "user_idx": u,
                    "item_idx": nj,
                    "origin_date": bundle.origin_date,
                    "horizon_end_date": horizon_end,
                    "ownership_at_origin": n_own,
                    "is_eligible_candidate": bool(cand_matrix[u, nj]),
                    "label": 0,
                    "followup_months": int(outcomes.followup_months_observed[u]),
                    "is_censored": bool(outcomes.censored_mask[u]),
                    "is_non_adopter_negative": False,
                    "sample_weight": 1.0,
                }
            )
            row_id += 1

    # M04C-NEW-03: Optional population-aligned non-adopter negative sampling
    non_adopter_neg_count = 0
    if config.include_non_adopter_negatives and config.non_adopter_negative_ratio > 0.0 and len(positives) > 0:
        has_any_acq = (outcomes.raw_acquisitions & cand_matrix).any(axis=1)
        non_adopter_users = np.flatnonzero(user_mask & (~has_any_acq) & cand_matrix.any(axis=1))
        target_na_negs = int(round(len(positives) * float(config.non_adopter_negative_ratio)))
        if len(non_adopter_users) > 0 and target_na_negs > 0:
            sampled_na_users = rng.choice(non_adopter_users, size=target_na_negs, replace=True)
            for u_na in sampled_na_users:
                u_int = int(u_na)
                cands_na = np.flatnonzero(cand_matrix[u_int])
                if len(cands_na) == 0:
                    continue
                if config.distribution == "popularity_weighted":
                    probs = item_weights[cands_na]
                    probs = probs / probs.sum()
                    nj = int(rng.choice(cands_na, p=probs))
                else:
                    nj = int(rng.choice(cands_na))
                rows.append(
                    {
                        "row_id": row_id,
                        "customer_id": bundle.customer_ids[u_int],
                        "user_idx": u_int,
                        "item_idx": nj,
                        "origin_date": bundle.origin_date,
                        "horizon_end_date": horizon_end,
                        "ownership_at_origin": int(bundle.ownership_state[u_int, nj]),
                        "is_eligible_candidate": bool(cand_matrix[u_int, nj]),
                        "label": 0,
                        "followup_months": int(outcomes.followup_months_observed[u_int]),
                        "is_censored": bool(outcomes.censored_mask[u_int]),
                        "is_non_adopter_negative": True,
                        "sample_weight": 1.0,
                    }
                )
                row_id += 1
                non_adopter_neg_count += 1

    df = pd.DataFrame(
        rows,
        columns=[
            "row_id",
            "customer_id",
            "user_idx",
            "item_idx",
            "origin_date",
            "horizon_end_date",
            "ownership_at_origin",
            "is_eligible_candidate",
            "label",
            "followup_months",
            "is_censored",
            "is_non_adopter_negative",
            "sample_weight",
        ],
    )
    df = _apply_weights(df, config.weighting)

    neg_df = df.loc[df["label"] == 0]
    neg_dups = int(neg_df.duplicated(["origin_date", "user_idx", "item_idx"]).sum()) if not neg_df.empty else 0
    neg_owned = int((neg_df["ownership_at_origin"] == STATE_OWNED).sum()) if not neg_df.empty else 0
    neg_unknown = int((neg_df["ownership_at_origin"] == STATE_UNKNOWN).sum()) if not neg_df.empty else 0
    neg_censored = int(neg_df["is_censored"].sum()) if not neg_df.empty else 0

    diagnostics = {
        "mode": config.mode,
        "origin_date": bundle.origin_date,
        "horizon_end_date": horizon_end,
        "require_exact_origin_snapshot": config.require_exact_origin_snapshot,
        "stale_users_excluded": stale_excluded,
        "total_available_positives": total_available_positives,
        "sampled_positives": int((df["label"] == 1).sum()),
        "sampled_negatives": int(len(neg_df)),
        "sampled_non_adopter_negatives": non_adopter_neg_count,
        "negative_duplicates_beyond_first": neg_dups,
        "negative_unique_pairs": int(len(neg_df.drop_duplicates(["origin_date", "user_idx", "item_idx"]))) if not neg_df.empty else 0,
        "negatives_owned_at_origin": neg_owned,
        "negatives_unknown_at_origin": neg_unknown,
        "negatives_censored": neg_censored,
        "reduced_negative_pools": reduced_pools,
        "zero_negative_pools": zero_pools,
        "negatives_per_positive_distribution": {str(k): int(v) for k, v in sorted(neg_per_pos_counts.items())},
        "replace": config.replace,
        "distribution": config.distribution,
        "weighting": config.weighting,
        "pair_sha256": supervised_pair_hash(df) if not df.empty else hashlib.sha256(b"").hexdigest(),
    }
    return df, diagnostics


def sample_multi_origin_corrected_temporal(
    origin_pairs: list[tuple[AsOfBundle, HorizonOutcomes]],
    config: NegativeSamplingConfig,
    fit_cutoff_date: int,
) -> tuple[pd.DataFrame, dict]:
    """Sample and concatenate supervised observations across multiple mature origins (M04-07).

    Enforces maturity (horizon_end_date <= fit_cutoff_date) on EVERY origin before
    sampling and assigns globally unique row_ids across origins.
    """
    fit_cutoff = int(fit_cutoff_date)
    if not origin_pairs:
        raise ValueError("origin_pairs cannot be empty.")

    per_origin_dfs: list[pd.DataFrame] = []
    per_origin_diags: list[dict] = []
    next_row_id = 0
    seen_origins: set[int] = set()
    ref_products = origin_pairs[0][0].product_ids

    # Evenly distribute max_positive_pairs cap across origins if specified
    per_origin_cap = (
        max(1, int(config.max_positive_pairs) // len(origin_pairs))
        if config.max_positive_pairs is not None
        else None
    )

    for idx_o, (bundle, outcomes) in enumerate(sorted(origin_pairs, key=lambda x: x[0].origin_date)):
        orig = bundle.origin_date
        if orig in seen_origins:
            raise ValueError(f"Duplicate origin_date in multi-origin sampling: {orig}")
        seen_origins.add(orig)
        if bundle.product_ids != ref_products:
            raise ValueError(f"Product catalog mismatch at origin {orig}.")

        h_end = int(outcomes.horizon_dates[-1])
        if orig > fit_cutoff or h_end > fit_cutoff:
            raise TemporalLeakageError(
                f"Immature origin {orig} (horizon_end={h_end}) exceeds fit_cutoff={fit_cutoff}."
            )

        sub_cfg = NegativeSamplingConfig(
            mode=config.mode,
            negatives_per_positive=config.negatives_per_positive,
            replace=config.replace,
            distribution=config.distribution,
            popularity_exponent=config.popularity_exponent,
            max_positive_pairs=per_origin_cap,
            exclude_censored_horizons=config.exclude_censored_horizons,
            require_exact_origin_snapshot=config.require_exact_origin_snapshot,
            include_non_adopter_negatives=config.include_non_adopter_negatives,
            non_adopter_negative_ratio=config.non_adopter_negative_ratio,
            weighting=config.weighting,
            random_state=int(config.random_state) + idx_o * 1009,
        )
        df_o, diag_o = sample_corrected_temporal(
            bundle,
            outcomes,
            sub_cfg,
            row_id_offset=next_row_id,
            fit_cutoff_date=fit_cutoff,
        )
        next_row_id += len(df_o)
        per_origin_dfs.append(df_o)
        per_origin_diags.append(diag_o)

    combined = pd.concat(per_origin_dfs, ignore_index=True) if per_origin_dfs else pd.DataFrame()
    if not combined.empty and combined["row_id"].duplicated().any():
        raise AssertionError("Global row_id collision across origins.")

    summary = {
        "fit_cutoff_date": fit_cutoff,
        "n_origins": len(per_origin_diags),
        "origins": [d["origin_date"] for d in per_origin_diags],
        "total_rows": int(len(combined)),
        "total_positives": int((combined["label"] == 1).sum()) if not combined.empty else 0,
        "total_negatives": int((combined["label"] == 0).sum()) if not combined.empty else 0,
        "pair_sha256": supervised_pair_hash(combined) if not combined.empty else hashlib.sha256(b"").hexdigest(),
        "per_origin": per_origin_diags,
    }
    return combined, summary


def _apply_weights(df: pd.DataFrame, weighting: str) -> pd.DataFrame:
    if df.empty or weighting == "unit":
        return df
    if weighting == "inverse_pair_frequency":
        out = df.copy()
        group_cols = ["origin_date", "user_idx", "item_idx", "label"] if "origin_date" in out.columns else ["user_idx", "item_idx", "label"]
        counts = out.groupby(group_cols)["row_id"].transform("count").astype(np.float64)
        out["sample_weight"] = 1.0 / counts
        return out
    raise ValueError(f"Unsupported weighting mode: {weighting}")


def join_features_and_labels_by_row_id(
    pairs_df: pd.DataFrame,
    features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly merge feature rows and supervised targets via globally unique row_id."""
    if "row_id" not in pairs_df.columns or "row_id" not in features_df.columns:
        raise ValueError("Both pairs_df and features_df must carry stable integer row_id.")
    if pairs_df["row_id"].duplicated().any() or features_df["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id values detected.")
    if set(pairs_df["row_id"].tolist()) != set(features_df["row_id"].tolist()):
        raise ValueError("row_id sets differ between pairs_df and features_df.")

    merged = pairs_df.merge(
        features_df,
        on="row_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_feat"),
    )
    if len(merged) != len(pairs_df):
        raise AssertionError("Merged row count mismatch.")
    for col in ("user_idx", "item_idx", "origin_date"):
        fcol = f"{col}_feat"
        if fcol in merged.columns:
            if not np.array_equal(merged[col].to_numpy(), merged[fcol].to_numpy()):
                raise AssertionError(f"{col} mismatch after row_id join.")
            merged = merged.drop(columns=[fcol])
    if "customer_id_feat" in merged.columns:
        if not np.array_equal(merged["customer_id"].astype(str).to_numpy(), merged["customer_id_feat"].astype(str).to_numpy()):
            raise AssertionError("customer_id mismatch after row_id join.")
        merged = merged.drop(columns=["customer_id_feat"])
    return merged.sort_values("row_id", kind="mergesort").reset_index(drop=True)
