"""Hardened evaluation metrics and paired inference (Mission 04C).

Fixes applied over Mission 04:
- M04-05: validate_recommendations() runs BEFORE any integer conversion, rejecting
  non-integer floats (e.g. 0.9), booleans, NaN/inf, out-of-range indices, duplicates,
  non-trailing padding, AND any item violating eligible_candidates (owned or unknown).
- M04C-NEW-06: average_across_seeds() validates equal lengths, finiteness, and exact
  customer_id alignment across seeds.
"""
from __future__ import annotations

import math

import numpy as np


RELEVANCE_AND_VARIETY_METRICS: tuple[str, ...] = (
    "precision@5",
    "recall@5",
    "ndcg@5",
    "map@5",
    "hitrate@5",
    "f1@5",
    "ncv@5",
)


def validate_recommendations(
    recommendations: np.ndarray,
    catalog_size: int,
    eligible_candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Validate raw recommendation array BEFORE any dtype coercion (fixes M04-05)."""
    arr = np.asarray(recommendations)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected recommendation array with shape (N, 5), got {arr.shape}.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"Recommendation indices must have integer dtype (got {arr.dtype}); silent float/bool cast is prohibited."
        )
    a = arr.astype(np.int64, copy=False)
    if np.any((a < -1) | (a >= int(catalog_size))):
        raise ValueError(f"Recommendation index out of bounds [-1, {catalog_size - 1}].")
    for j in range(1, 5):
        if np.any((a[:, j] >= 0) & (a[:, j - 1] < 0)):
            raise ValueError("Non-trailing -1 padding detected in recommendations.")
        if np.any((a[:, j] >= 0) & np.any(a[:, j, None] == a[:, :j], axis=1)):
            raise ValueError("Duplicate product index detected in recommendation list.")

    if eligible_candidates is not None:
        elig = np.asarray(eligible_candidates, dtype=bool)
        if elig.shape != (len(a), int(catalog_size)):
            raise ValueError(
                f"eligible_candidates shape {elig.shape} does not match ({len(a)}, {catalog_size})."
            )
        valid = a >= 0
        safe = np.maximum(a, 0)
        inadmissible = valid & (~elig[np.arange(len(a))[:, None], safe])
        if np.any(inadmissible):
            n_bad = int(inadmissible.sum())
            raise ValueError(
                f"Ineligible (already-owned or unknown-state) product recommended in {n_bad} slots."
            )
    return a


def evaluate_vectorized(
    recommendations: np.ndarray,
    truth: np.ndarray,
    category_codes: np.ndarray,
    eligible_candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized per-user evaluation with pre-cast strict validation (M04-05)."""
    t = np.asarray(truth)
    if t.ndim != 2 or t.dtype != np.bool_:
        t = np.asarray(truth, dtype=bool)
    if len(category_codes) != t.shape[1]:
        raise ValueError("category_codes length does not match catalog width of truth.")
    # Validate BEFORE any cast!
    a = validate_recommendations(recommendations, t.shape[1], eligible_candidates=eligible_candidates)
    if len(a) != len(t):
        raise ValueError("Row alignment mismatch between recommendations and truth.")

    valid = a >= 0
    safe = np.maximum(a, 0)
    hits = t[np.arange(len(a))[:, None], safe] & valid
    nh = hits.sum(axis=1)
    nr = t.sum(axis=1)

    p = nh / 5.0
    r = np.divide(nh, nr, out=np.zeros(len(a), dtype=np.float64), where=nr > 0)
    weights = 1.0 / np.log2(np.arange(2, 7, dtype=np.float64))
    ideal = np.r_[0.0, np.cumsum(weights)][np.minimum(nr, 5)]
    dcg = (hits * weights).sum(axis=1)
    ndcg = np.divide(dcg, ideal, out=np.zeros(len(a), dtype=np.float64), where=ideal > 0)
    ap_num = (hits * np.cumsum(hits, axis=1) / np.arange(1, 6, dtype=np.float64)).sum(axis=1)
    ap = np.divide(ap_num, np.minimum(nr, 5), out=np.zeros(len(a), dtype=np.float64), where=nr > 0)
    f1 = np.divide(2.0 * p * r, p + r, out=np.zeros(len(a), dtype=np.float64), where=(p + r) > 0)

    cat = np.asarray(category_codes)[safe]
    distinct = valid.copy()
    for j in range(1, 5):
        distinct[:, j] &= ~np.any((cat[:, j, None] == cat[:, :j]) & valid[:, :j], axis=1)
    lengths = valid.sum(axis=1)
    ncv = np.divide(distinct.sum(axis=1), lengths, out=np.zeros(len(a), dtype=np.float64), where=lengths > 0)
    return np.column_stack([p, r, ndcg, ap, (nh > 0).astype(np.float64), f1, ncv])


def evaluate_independent_scalar(
    recommendations: np.ndarray,
    truth: np.ndarray,
    category_codes: np.ndarray,
    eligible_candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Independent pure-Python scalar oracle verifying vectorized metrics."""
    t = np.asarray(truth, dtype=bool)
    a = validate_recommendations(recommendations, t.shape[1], eligible_candidates=eligible_candidates)
    if len(a) != len(t):
        raise ValueError("Row alignment mismatch between recommendations and truth.")
    cats = np.asarray(category_codes).tolist()
    out = np.zeros((len(a), 7), dtype=np.float64)
    for u in range(len(a)):
        rel_set = {j for j in range(t.shape[1]) if bool(t[u, j])}
        rec_list = [int(x) for x in a[u] if int(x) >= 0]
        hits = 0
        dcg = 0.0
        ap_sum = 0.0
        for rank, item in enumerate(rec_list, start=1):
            if item in rel_set:
                hits += 1
                dcg += 1.0 / math.log2(rank + 1)
                ap_sum += hits / rank
        nr = len(rel_set)
        p = hits / 5.0
        r = (hits / nr) if nr > 0 else 0.0
        idcg = sum(1.0 / math.log2(k + 1) for k in range(1, min(nr, 5) + 1))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        ap = (ap_sum / min(nr, 5)) if nr > 0 else 0.0
        hr = 1.0 if hits > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        ncv = (len({cats[i] for i in rec_list}) / len(rec_list)) if rec_list else 0.0
        out[u] = [p, r, ndcg, ap, hr, f1, ncv]
    return out


def aggregate_metrics(
    per_user_values: np.ndarray,
    recommendations: np.ndarray,
    catalog_size: int,
    eligible_candidates: np.ndarray | None = None,
    uncensored_mask: np.ndarray | None = None,
) -> dict:
    """Aggregate primary metrics and optional secondary uncensored-subpopulation metrics."""
    if len(per_user_values) == 0:
        raise ValueError("Cannot aggregate over empty cohort.")
    a = validate_recommendations(recommendations, catalog_size, eligible_candidates=eligible_candidates)
    means = dict(zip(RELEVANCE_AND_VARIETY_METRICS, per_user_values.mean(axis=0).tolist()))
    covered = np.unique(a[a >= 0])
    lengths = (a >= 0).sum(axis=1)
    len_dist = {str(k): int((lengths == k).sum()) for k in range(6)}

    eligible_union_count = (
        int(np.asarray(eligible_candidates, dtype=bool).any(axis=0).sum())
        if eligible_candidates is not None
        else catalog_size
    )
    means.update(
        {
            "evaluated_users": int(len(per_user_values)),
            "coverage": float(len(covered) / catalog_size),
            "coverage_count": int(len(covered)),
            "catalog_size": int(catalog_size),
            "coverage_eligible_union": float(len(covered) / max(1, eligible_union_count)),
            "eligible_union_size": eligible_union_count,
            "mean_list_length": float(lengths.mean()),
            "list_length_distribution": len_dist,
        }
    )
    if uncensored_mask is not None:
        um = np.asarray(uncensored_mask, dtype=bool)
        if len(um) != len(per_user_values):
            raise ValueError("uncensored_mask length mismatch.")
        n_unc = int(um.sum())
        if n_unc > 0:
            sub_means = dict(zip(RELEVANCE_AND_VARIETY_METRICS, per_user_values[um].mean(axis=0).tolist()))
            sub_cov = np.unique(a[um][a[um] >= 0])
            sub_means.update(
                {
                    "evaluated_users": n_unc,
                    "coverage": float(len(sub_cov) / catalog_size),
                    "coverage_count": int(len(sub_cov)),
                }
            )
            means["secondary_uncensored_subpopulation"] = sub_means
        else:
            means["secondary_uncensored_subpopulation"] = {"evaluated_users": 0, "status": "EMPTY"}
    return means


def paired_inference(
    differences: np.ndarray,
    seed: int = 42,
    bootstrap: int = 1000,
    permutations: int = 10000,
    batch_size: int = 100,
) -> dict:
    d = np.asarray(differences, dtype=np.float64)
    if len(d) == 0 or not np.isfinite(d).all():
        raise ValueError("Invalid paired difference vector.")
    rng = np.random.default_rng(int(seed))
    n = len(d)

    boot = np.empty(int(bootstrap), dtype=np.float64)
    for b in range(int(bootstrap)):
        boot[b] = d[rng.integers(0, n, size=n)].mean()

    observed = abs(float(d.mean()))
    exceed = 0
    done = 0
    choices = np.asarray([-1, 1], dtype=np.int8)
    while done < int(permutations):
        cur = min(int(batch_size), int(permutations) - done)
        signs = rng.choice(choices, size=(cur, n))
        exceed += int((np.abs((signs * d).mean(axis=1)) >= observed).sum())
        done += cur

    p_num = exceed + 1
    p_den = int(permutations) + 1
    return {
        "delta": float(d.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "raw_p": float(p_num / p_den),
        "exceedance_count": int(exceed),
        "p_numerator": int(p_num),
        "p_denominator": int(p_den),
        "p_min_resolution": float(1.0 / p_den),
        "bootstrap_repetitions": int(bootstrap),
        "permutation_repetitions": int(permutations),
        "seed": int(seed),
        "n_units": int(n),
    }


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    out = np.empty(len(p), dtype=np.float64)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * float(p[idx]))
        out[idx] = min(1.0, running)
    return out


def average_across_seeds(
    per_seed_vectors: list[np.ndarray],
    per_seed_customer_ids: list[tuple[str, ...] | list[str]] | None = None,
) -> tuple[np.ndarray, dict]:
    """Average per-customer metrics across fit seeds with alignment validation (M04C-NEW-06)."""
    if not per_seed_vectors:
        raise ValueError("per_seed_vectors cannot be empty.")
    vecs = [np.asarray(v, dtype=np.float64) for v in per_seed_vectors]
    n0 = len(vecs[0])
    for idx_s, v in enumerate(vecs):
        if v.ndim != 1 or len(v) != n0 or not np.isfinite(v).all():
            raise ValueError(f"Seed vector {idx_s} has invalid length or non-finite values.")
    if per_seed_customer_ids is not None:
        if len(per_seed_customer_ids) != len(vecs):
            raise ValueError("per_seed_customer_ids count does not match per_seed_vectors.")
        ref_ids = tuple(str(x) for x in per_seed_customer_ids[0])
        if len(ref_ids) != n0 or len(set(ref_ids)) != n0:
            raise ValueError("Duplicate or misaligned customer_ids in seed 0.")
        for idx_s, cids in enumerate(per_seed_customer_ids[1:], start=1):
            if tuple(str(x) for x in cids) != ref_ids:
                raise ValueError(f"Customer ID ordering mismatch in seed {idx_s}.")

    mat = np.vstack(vecs)
    per_seed_means = mat.mean(axis=1)
    customer_avg = mat.mean(axis=0)
    seed_summary = {
        "n_seeds": int(mat.shape[0]),
        "per_seed_means": per_seed_means.tolist(),
        "mean_across_seeds": float(per_seed_means.mean()),
        "std_across_seeds_ddof1": float(per_seed_means.std(ddof=1)) if mat.shape[0] > 1 else 0.0,
        "min_seed_mean": float(per_seed_means.min()),
        "max_seed_mean": float(per_seed_means.max()),
    }
    return customer_avg, seed_summary


def customer_clustered_multi_origin_inference(
    origin_customer_deltas: dict[int, dict[str, float]],
    seed: int = 42,
    bootstrap: int = 1000,
    permutations: int = 10000,
    origin_weighting: str = "equal_origin_weight",
) -> dict:
    origins = sorted(origin_customer_deltas.keys())
    if not origins:
        raise ValueError("No origins provided.")
    all_cids = sorted({cid for o in origins for cid in origin_customer_deltas[o].keys()})
    cid_to_idx = {c: i for i, c in enumerate(all_cids)}
    n_cust = len(all_cids)
    n_orig = len(origins)

    delta_mat = np.zeros((n_cust, n_orig), dtype=np.float64)
    present_mat = np.zeros((n_cust, n_orig), dtype=bool)
    for o_col, orig in enumerate(origins):
        for cid, val in origin_customer_deltas[orig].items():
            if not np.isfinite(val):
                raise ValueError(f"Non-finite delta for customer at origin {orig}.")
            u = cid_to_idx[cid]
            delta_mat[u, o_col] = float(val)
            present_mat[u, o_col] = True

    orig_counts = present_mat.sum(axis=0).astype(np.float64)
    if np.any(orig_counts == 0):
        raise ValueError("An origin has zero customers.")

    if origin_weighting == "equal_origin_weight":
        cluster_scores = (delta_mat / (n_orig * orig_counts[None, :])).sum(axis=1) * n_cust
    elif origin_weighting == "customer_average":
        counts_u = present_mat.sum(axis=1).astype(np.float64)
        cluster_scores = delta_mat.sum(axis=1) / counts_u
    else:
        raise ValueError(f"Unsupported origin_weighting: {origin_weighting}")

    res = paired_inference(cluster_scores, seed=seed, bootstrap=bootstrap, permutations=permutations)
    res.update(
        {
            "n_origins": n_orig,
            "origins": origins,
            "unique_customers_clustered": n_cust,
            "total_customer_origin_observations": int(present_mat.sum()),
            "origin_weighting": origin_weighting,
            "per_origin_means": {
                str(orig): float(delta_mat[present_mat[:, col], col].mean())
                for col, orig in enumerate(origins)
            },
            "between_origin_std_ddof1": float(
                np.std([delta_mat[present_mat[:, col], col].mean() for col in range(n_orig)], ddof=1)
            )
            if n_orig > 1
            else 0.0,
        }
    )
    return res
