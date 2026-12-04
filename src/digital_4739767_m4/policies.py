"""Fair decision and diversification policies: MC-NBA, MMR, Pareto (Mission 04C).

Fixes applied over Mission 04:
- M04-11: Explicit align_products_to_catalog(products_df, product_ids) so policies
  never depend silently on CSV row order; identical eligibility constraint parity
  (ownership-only AND ownership+age) supported in BOTH MC-NBA and MMR.
- M04C-NEW-05: Ineligible items are masked to -inf BEFORE relevance min-max
  normalization so already-owned product scores never compress eligible scores
  or distort value_weight / MMR lambda trade-offs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import normalize_scores


@dataclass(frozen=True)
class PolicyOutput:
    recommendations: np.ndarray     # (N, top_n) int64 padded with -1
    list_lengths: np.ndarray        # (N,) int32 in [0, top_n]
    eligible_candidate_counts: np.ndarray  # (N,) int32 count after all policy constraints
    filled_after_cap_count: int
    short_list_count: int
    empty_list_count: int
    policy_metadata: dict


def align_products_to_catalog(
    products_df: pd.DataFrame,
    product_ids: tuple[str, ...] | list[str] | None,
) -> pd.DataFrame:
    """Strictly align products_df rows to exact catalog product_ids order (M04-11)."""
    df = products_df.copy()
    if "product_id" not in df.columns:
        raise ValueError("products_df must contain a 'product_id' column.")
    df["product_id"] = df["product_id"].astype(str)
    if df["product_id"].duplicated().any():
        raise ValueError("Duplicate product_id entries in products_df.")
    if product_ids is None:
        return df.reset_index(drop=True)
    target = [str(x) for x in product_ids]
    present = set(df["product_id"].tolist())
    expected = set(target)
    if present != expected:
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        raise ValueError(f"products_df catalog mismatch: missing={missing}, extra={extra}.")
    return df.set_index("product_id").loc[target].reset_index()


def build_age_eligibility_mask(
    profiles_df: pd.DataFrame,
    products_aligned: pd.DataFrame,
) -> np.ndarray:
    n_users = len(profiles_df)
    n_items = len(products_aligned)
    eligible = np.ones((n_users, n_items), dtype=bool)
    ages = pd.to_numeric(
        profiles_df.get("age", pd.Series(np.nan, index=profiles_df.index)),
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    for j in range(n_items):
        row = products_aligned.iloc[j]
        min_a = pd.to_numeric(pd.Series([row.get("min_age", np.nan)]), errors="coerce").iloc[0]
        max_a = pd.to_numeric(pd.Series([row.get("max_age", np.nan)]), errors="coerce").iloc[0]
        mask = np.ones(n_users, dtype=bool)
        if not pd.isna(min_a):
            mask &= np.isnan(ages) | (ages >= float(min_a))
        if not pd.isna(max_a):
            mask &= np.isnan(ages) | (ages <= float(max_a))
        eligible[:, j] = mask
    return eligible


def _resolve_effective_eligibility(
    ownership_eligible_mask: np.ndarray,
    products_aligned: pd.DataFrame,
    apply_age_rules: bool,
    profiles_df: pd.DataFrame | None,
) -> np.ndarray:
    cand_mask = np.asarray(ownership_eligible_mask, dtype=bool).copy()
    if cand_mask.shape[1] != len(products_aligned):
        raise ValueError(
            f"Candidate mask width ({cand_mask.shape[1]}) != product catalog size ({len(products_aligned)})."
        )
    if apply_age_rules:
        if profiles_df is None:
            raise ValueError("profiles_df is required when apply_age_rules=True.")
        if len(profiles_df) != cand_mask.shape[0]:
            raise ValueError("profiles_df row count does not match relevance_scores / candidate mask.")
        cand_mask &= build_age_eligibility_mask(profiles_df, products_aligned)
    return cand_mask


def _normalize_eligible_only(scores_row: np.ndarray, eligible_row: np.ndarray) -> np.ndarray:
    """Normalize scores strictly over finite ELIGIBLE candidates (fixes M04C-NEW-05)."""
    masked = np.where(eligible_row, scores_row, -np.inf)
    return normalize_scores(masked)


def _pad_lists(lists: list[list[int]], top_n: int) -> tuple[np.ndarray, np.ndarray]:
    mat = np.full((len(lists), top_n), -1, dtype=np.int64)
    lens = np.zeros(len(lists), dtype=np.int32)
    for i, rec in enumerate(lists):
        k = min(top_n, len(rec))
        if k > 0:
            mat[i, :k] = rec[:k]
        lens[i] = k
    return mat, lens


def apply_mc_nba_policy(
    relevance_scores: np.ndarray,
    ownership_eligible_mask: np.ndarray,
    products_df: pd.DataFrame,
    value_weight: float = 0.2,
    apply_age_rules: bool = True,
    profiles_df: pd.DataFrame | None = None,
    max_per_category: int | None = 2,
    top_n: int = 5,
    product_ids: tuple[str, ...] | list[str] | None = None,
) -> PolicyOutput:
    """MC-NBA reranking with explicit catalog alignment and eligible-only relevance normalization."""
    if not 0.0 <= float(value_weight) <= 1.0:
        raise ValueError("value_weight must lie in [0, 1].")
    products_aligned = align_products_to_catalog(products_df, product_ids)
    rel_mat = np.asarray(relevance_scores, dtype=np.float64)
    if rel_mat.shape[1] != len(products_aligned):
        raise ValueError("relevance_scores width does not match product catalog size.")

    cand_mask = _resolve_effective_eligibility(
        ownership_eligible_mask, products_aligned, apply_age_rules, profiles_df
    )
    elig_counts = cand_mask.sum(axis=1).astype(np.int32)

    margin = pd.to_numeric(products_aligned["expected_margin"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    cost = pd.to_numeric(products_aligned["contact_cost"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    val_norm = normalize_scores(margin - cost)
    categories = products_aligned["category"].fillna("unknown").astype(str).to_numpy()

    w_val = float(value_weight)
    w_rel = 1.0 - w_val
    recs: list[list[int]] = []
    filled_after_cap = 0

    for u in range(rel_mat.shape[0]):
        elig_row = cand_mask[u] & np.isfinite(rel_mat[u])
        cands = np.flatnonzero(elig_row)
        if len(cands) == 0:
            recs.append([])
            continue
        r_norm = _normalize_eligible_only(rel_mat[u], elig_row)
        combined = w_rel * r_norm + w_val * val_norm
        ranked = cands[np.lexsort((cands, -combined[cands]))]

        if max_per_category is None:
            recs.append(ranked[:top_n].astype(int).tolist())
            continue

        selected: list[int] = []
        skipped: list[int] = []
        cat_counts: dict[str, int] = defaultdict(int)
        for item_j in ranked:
            j = int(item_j)
            cat = categories[j]
            if cat_counts[cat] < int(max_per_category):
                selected.append(j)
                cat_counts[cat] += 1
                if len(selected) == top_n:
                    break
            else:
                skipped.append(j)

        for j in skipped:
            if len(selected) == top_n:
                break
            selected.append(j)
            filled_after_cap += 1
        recs.append(selected[:top_n])

    rec_arr, lens = _pad_lists(recs, top_n)
    return PolicyOutput(
        recommendations=rec_arr,
        list_lengths=lens,
        eligible_candidate_counts=elig_counts,
        filled_after_cap_count=filled_after_cap,
        short_list_count=int((lens < top_n).sum()),
        empty_list_count=int((lens == 0).sum()),
        policy_metadata={
            "policy": "mc_nba",
            "value_weight": w_val,
            "relevance_weight": w_rel,
            "apply_age_rules": apply_age_rules,
            "max_per_category": max_per_category,
            "relevance_normalization": "eligible_candidates_only",
            "value_unit_disclaimer": "Abstract researcher-defined experimental weights, not observed banking profit.",
        },
    )


def apply_mmr_policy(
    relevance_scores: np.ndarray,
    ownership_eligible_mask: np.ndarray,
    products_df: pd.DataFrame,
    mmr_lambda: float = 0.5,
    apply_age_rules: bool = False,
    profiles_df: pd.DataFrame | None = None,
    top_n: int = 5,
    product_ids: tuple[str, ...] | list[str] | None = None,
) -> PolicyOutput:
    """MMR diversification with full eligibility parity (ownership-only or ownership+age, M04-11)."""
    if not 0.0 <= float(mmr_lambda) <= 1.0:
        raise ValueError("mmr_lambda must lie in [0, 1].")
    products_aligned = align_products_to_catalog(products_df, product_ids)
    rel_mat = np.asarray(relevance_scores, dtype=np.float64)
    if rel_mat.shape[1] != len(products_aligned):
        raise ValueError("relevance_scores width does not match product catalog size.")

    cand_mask = _resolve_effective_eligibility(
        ownership_eligible_mask, products_aligned, apply_age_rules, profiles_df
    )
    elig_counts = cand_mask.sum(axis=1).astype(np.int32)
    categories = products_aligned["category"].fillna("unknown").astype(str).to_numpy()
    lam = float(mmr_lambda)

    recs: list[list[int]] = []
    for u in range(rel_mat.shape[0]):
        elig_row = cand_mask[u] & np.isfinite(rel_mat[u])
        cands = np.flatnonzero(elig_row).astype(int).tolist()
        if not cands:
            recs.append([])
            continue
        r_norm = _normalize_eligible_only(rel_mat[u], elig_row)
        selected: list[int] = []
        selected_cats: set[str] = set()
        remaining = list(cands)

        while remaining and len(selected) < top_n:
            best_item = None
            best_score = -np.inf
            for j in remaining:
                max_sim = 1.0 if (selected and categories[j] in selected_cats) else 0.0
                score = lam * float(r_norm[j]) - (1.0 - lam) * max_sim
                if score > best_score + 1e-15 or (abs(score - best_score) <= 1e-15 and (best_item is None or j < best_item)):
                    best_score = score
                    best_item = j
            selected.append(int(best_item))
            selected_cats.add(categories[int(best_item)])
            remaining.remove(int(best_item))
        recs.append(selected)

    rec_arr, lens = _pad_lists(recs, top_n)
    return PolicyOutput(
        recommendations=rec_arr,
        list_lengths=lens,
        eligible_candidate_counts=elig_counts,
        filled_after_cap_count=0,
        short_list_count=int((lens < top_n).sum()),
        empty_list_count=int((lens == 0).sum()),
        policy_metadata={
            "policy": "mmr",
            "mmr_lambda": lam,
            "apply_age_rules": apply_age_rules,
            "relevance_normalization": "eligible_candidates_only",
            "similarity_definition": "1.0 if same predefined product category else 0.0",
        },
    )


def extract_pareto_frontier(
    df: pd.DataFrame,
    maximize_cols: tuple[str, ...] = ("ndcg@5", "ncv@5", "coverage"),
    tol: float = 1e-12,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    vals = df[list(maximize_cols)].to_numpy(dtype=np.float64)
    n = len(vals)
    is_dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        ge_all = np.all(vals >= vals[i] - tol, axis=1)
        gt_any = np.any(vals > vals[i] + tol, axis=1)
        ge_all[i] = False
        if np.any(ge_all & gt_any):
            is_dominated[i] = True
    out = df.copy()
    out["is_pareto_non_dominated"] = ~is_dominated
    return out.loc[~is_dominated].reset_index(drop=True)
