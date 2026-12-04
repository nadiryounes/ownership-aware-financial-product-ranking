"""LOT A — A04: Generalized Top-K (K=7) evaluation, independent scalar oracle, and cache recovery audit (Section 8)."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4 import __version__ as M06_PACKAGE_VERSION
from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS, evaluate_vectorized
from digital_4739767_m4.models import AuxiliaryModelCache, HPRRConfig
from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.pipeline_runner import scores_to_top5

from .common import AlignmentVerificationError, PrimaryRunContext, atomic_write_csv, json_safe

TOP_K_METRICS: tuple[str, ...] = ("precision", "recall", "ndcg", "map", "hitrate")


def scores_to_topk(scores: np.ndarray, eligible_mask: np.ndarray, top_k: int = 7) -> np.ndarray:
    """Deterministic top-K eligible ranking with lexical product-index tie-breaking matching scores_to_top5."""
    s = np.asarray(scores, dtype=np.float64)
    em = np.asarray(eligible_mask, dtype=bool)
    if s.shape != em.shape or s.ndim != 2:
        raise ValueError(f"scores shape {s.shape} and eligible_mask shape {em.shape} must match and be 2D.")
    n_users = s.shape[0]
    recs = np.full((n_users, int(top_k)), -1, dtype=np.int64)
    for u in range(n_users):
        elig = em[u] & np.isfinite(s[u])
        cands = np.flatnonzero(elig)
        if len(cands) == 0:
            continue
        ranked = cands[np.lexsort((cands, -s[u, cands]))]
        k = min(int(top_k), len(ranked))
        recs[u, :k] = ranked[:k]
    return recs


def validate_recommendations_at_k(
    recommendations: np.ndarray,
    n_items: int,
    top_k: int,
    eligible_candidates: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(recommendations)
    if arr.ndim != 2 or arr.shape[1] != int(top_k):
        raise ValueError(f"Expected recommendations shape (N, {top_k}), got {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Recommendations must have integer dtype, got {arr.dtype}")
    arr = arr.astype(np.int64, copy=False)
    for u in range(arr.shape[0]):
        seen: set[int] = set()
        pad_started = False
        for item in arr[u]:
            val = int(item)
            if val == -1:
                pad_started = True
                continue
            if pad_started:
                raise ValueError(f"Non-padded item after -1 padding at user {u}")
            if val < 0 or val >= int(n_items):
                raise ValueError(f"Out-of-bounds item {val} at user {u}")
            if val in seen:
                raise ValueError(f"Duplicate item {val} at user {u}")
            if eligible_candidates is not None and not bool(eligible_candidates[u, val]):
                raise ValueError(f"Ineligible item {val} recommended for user {u}")
            seen.add(val)
    return arr


def evaluate_vectorized_at_k(
    recommendations: np.ndarray,
    truth_mask: np.ndarray,
    *,
    top_k: int = 7,
    eligible_candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized per-user evaluation at arbitrary K.

    Columns: [precision@K, recall@K, ndcg@K, map@K, hitrate@K].
    Conventions:
    - Precision@K uses fixed denominator K even for short lists (0 for empty list).
    - AP@K denominator is min(K, |R_u|); if |R_u| > K, only the top K hits can be achieved so dividing by min(K, |R_u|) keeps AP@K in [0, 1].
    - Empty-truth users (|R_u| == 0) receive 0.0 for all five relevance metrics.
    """
    k = int(top_k)
    truth = np.asarray(truth_mask, dtype=bool)
    n_users, n_items = truth.shape
    recs = validate_recommendations_at_k(recommendations, n_items, k, eligible_candidates=eligible_candidates)

    out = np.zeros((n_users, len(TOP_K_METRICS)), dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ranks = np.arange(1, k + 1, dtype=np.float64)
    cum_idcg = np.concatenate([[0.0], np.cumsum(discounts)])

    valid_mask = recs >= 0
    safe_idx = np.where(valid_mask, recs, 0)
    hits = valid_mask & truth[np.arange(n_users)[:, None], safe_idx]
    hits_f = hits.astype(np.float64)

    n_rel = truth.sum(axis=1)
    has_rel = n_rel > 0
    n_hits = hits_f.sum(axis=1)

    out[has_rel, 0] = n_hits[has_rel] / float(k)  # precision@K
    out[has_rel, 1] = n_hits[has_rel] / n_rel[has_rel].astype(np.float64)  # recall@K

    dcg = (hits_f * discounts[None, :]).sum(axis=1)
    idcg = cum_idcg[np.minimum(n_rel, k)]
    out[has_rel, 2] = dcg[has_rel] / idcg[has_rel]  # ndcg@K

    cum_hits = np.cumsum(hits_f, axis=1)
    prec_at_r = (cum_hits / ranks[None, :]) * hits_f
    ap_denom = np.minimum(n_rel, k).astype(np.float64)
    out[has_rel, 3] = prec_at_r[has_rel].sum(axis=1) / ap_denom[has_rel]  # map@K (AP@K)

    out[has_rel, 4] = (n_hits[has_rel] > 0.0).astype(np.float64)  # hitrate@K
    return out


def evaluate_independent_scalar_at_k(
    recommendations: np.ndarray,
    truth_mask: np.ndarray,
    *,
    top_k: int = 7,
    eligible_candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-Python independent scalar oracle for top-K metrics (does not share vectorized code)."""
    k = int(top_k)
    truth = np.asarray(truth_mask, dtype=bool)
    n_users, n_items = truth.shape
    recs = validate_recommendations_at_k(recommendations, n_items, k, eligible_candidates=eligible_candidates)
    out = np.zeros((n_users, len(TOP_K_METRICS)), dtype=np.float64)
    for u in range(n_users):
        rel_set = {j for j in range(n_items) if bool(truth[u, j])}
        nr = len(rel_set)
        if nr == 0:
            continue
        rec_list = [int(x) for x in recs[u] if int(x) >= 0]
        hits_so_far = 0
        dcg = 0.0
        ap_sum = 0.0
        for rank_idx, item in enumerate(rec_list, start=1):
            if item in rel_set:
                hits_so_far += 1
                dcg += 1.0 / math.log2(rank_idx + 1.0)
                ap_sum += hits_so_far / float(rank_idx)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(nr, k) + 1))
        out[u, 0] = hits_so_far / float(k)
        out[u, 1] = hits_so_far / float(nr)
        out[u, 2] = dcg / idcg if idcg > 0.0 else 0.0
        out[u, 3] = ap_sum / float(min(nr, k))
        out[u, 4] = 1.0 if hits_so_far > 0 else 0.0
    return out


def _try_recover_baseline_from_cache(
    ctx: PrimaryRunContext,
    family: str,
    winner_cfg: dict[str, Any],
    origin: int,
    seed: int,
) -> tuple[np.ndarray | None, str]:
    """Attempt strictly read-only recovery of a baseline's fitted state from persistent cache (zero retraining)."""
    if not ctx.cache_reader.available:
        return None, "persistent_cache_unavailable"

    bundle = ctx.get_bundle(origin)
    coh = ctx.get_cohort(origin)
    c_idx = coh.selected_user_indices
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    als_solver_mode = str(rt_hw.get("als_solver_mode", "batched_cuda"))
    neighbor_backend = str(rt_hw.get("neighbor_backend", "blocked_revised_cpu"))
    neighbor_dtype = str(rt_hw.get("neighbor_dtype", "float64"))

    # HPRR's fixed auxiliary cache stores clusters=5, min_cluster_users=20, item_cf_shrinkage=0.0,
    # als_factors=16, als_alpha=20.0, als_regularization=0.08, als_iterations=5, lookback='all', half_life=None.
    hprr_default_cfg = HPRRConfig(
        neighbor_backend=neighbor_backend,  # type: ignore[arg-type]
        neighbor_dtype=neighbor_dtype,  # type: ignore[arg-type]
        als_solver_mode=als_solver_mode,  # type: ignore[arg-type]
        random_state=int(seed),
    )

    if family == "implicit_als":
        fps = bundle.content_fingerprints()
        als_key = ctx.cache_reader.make_key(
            "als_factors",
            {
                "origin_date": int(bundle.origin_date),
                "registry_sha256": fps["user_registry_sha256"],
                "product_ids_sha256": fps["product_ids_sha256"],
                "policy_sha256": fps["policy_sha256"],
                "interaction_matrix_sha256": fps["interaction_matrix_sha256"],
                "source_data_digest": fps["source_data_digest"],
                "factors": int(winner_cfg["factors"]),
                "alpha": float(winner_cfg["alpha"]),
                "regularization": float(winner_cfg["regularization"]),
                "iterations": int(winner_cfg["iterations"]),
                "solver_mode": als_solver_mode,
                "random_state": int(seed),
                "code_version": ctx.pipeline_version or M06_PACKAGE_VERSION,
            },
        )
        hit, als_obj = ctx.cache_reader.get_pickle("als_factors", als_key)
        if hit and als_obj is not None:
            return als_obj.score_batch(c_idx), "recovered_from_als_factors_cache"
        return None, "winning_als_hyperparameters_not_in_als_factors_cache"

    if family == "segment_popularity":
        if (
            int(winner_cfg["clusters"]) == hprr_default_cfg.clusters
            and winner_cfg.get("lookback_months") == "all"
            and winner_cfg.get("time_decay_half_life_months") is None
        ):
            bkey = AuxiliaryModelCache.make_base_aux_key(bundle, hprr_default_cfg)
            disk_key = ctx.cache_reader.make_key("auxiliary", {"base_aux_key": bkey})
            hit, base_models = ctx.cache_reader.get_pickle("auxiliary", disk_key)
            if hit and isinstance(base_models, dict) and "segment_popularity" in base_models:
                return base_models["segment_popularity"].score_batch(c_idx), "recovered_from_auxiliary_cache"
        return None, "winning_segment_popularity_not_cached"

    if family == "cluster_item_cf":
        if (
            int(winner_cfg["clusters"]) == hprr_default_cfg.clusters
            and int(winner_cfg["min_cluster_users"]) == hprr_default_cfg.min_cluster_users
            and float(winner_cfg["shrinkage"]) == hprr_default_cfg.item_cf_shrinkage
            and winner_cfg.get("lookback_months") == "all"
        ):
            bkey = AuxiliaryModelCache.make_base_aux_key(bundle, hprr_default_cfg)
            disk_key = ctx.cache_reader.make_key("auxiliary", {"base_aux_key": bkey})
            hit, base_models = ctx.cache_reader.get_pickle("auxiliary", disk_key)
            if hit and isinstance(base_models, dict) and "cluster_item_cf" in base_models:
                return base_models["cluster_item_cf"].score_batch(c_idx), "recovered_from_auxiliary_cache"
        return None, "winning_cluster_item_cf_not_cached"

    return None, f"standalone_{family}_fitted_state_not_persisted_in_m06_cache"


def _summarize_top7_matrix(
    per_user_k7: np.ndarray,
    recs_k7: np.ndarray,
    truth_mask: np.ndarray,
    n_items: int,
) -> dict[str, dict[str, float | int]]:
    has_rel = truth_mask.any(axis=1)
    n_total = int(len(truth_mask))
    n_adopters = int(has_rel.sum())
    n_empty = n_total - n_adopters

    def _agg(mask: np.ndarray) -> dict[str, float | int]:
        n = int(mask.sum())
        if n == 0:
            return {
                "n_users": 0,
                "precision@7": 0.0,
                "recall@7": 0.0,
                "ndcg@7": 0.0,
                "map@7": 0.0,
                "hitrate@7": 0.0,
                "mean_list_length": 0.0,
                "coverage": 0.0,
            }
        sub = per_user_k7[mask]
        sub_recs = recs_k7[mask]
        lens = (sub_recs >= 0).sum(axis=1)
        valid_items = sub_recs[sub_recs >= 0]
        cov = float(len(np.unique(valid_items)) / float(n_items)) if len(valid_items) else 0.0
        return {
            "n_users": n,
            "precision@7": float(sub[:, 0].mean()),
            "recall@7": float(sub[:, 1].mean()),
            "ndcg@7": float(sub[:, 2].mean()),
            "map@7": float(sub[:, 3].mean()),
            "hitrate@7": float(sub[:, 4].mean()),
            "mean_list_length": float(lens.mean()),
            "coverage": cov,
        }

    return {
        "p3_all": {**_agg(np.ones(n_total, dtype=bool)), "empty_truth_users": n_empty},
        "adopter_conditional": {**_agg(has_rel), "empty_truth_users": 0},
    }


def run_a04_top7_evaluation(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    alignment_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute MAP@7 and top-7 metrics for HPRR and any cache-recoverable baselines without retraining."""
    if ctx.products_df is None:
        raise RuntimeError("A04 requires products_df for K=5 alignment cross-verification.")
    category_codes = pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
    checkpoints = ctx.load_all_checkpoints()
    n_items = len(ctx.product_ids)

    # Index outer_eval checkpoints by (family, origin, seed)
    outer_ckpts: dict[tuple[str, int, int], tuple[str, dict[str, Any]]] = {}
    winner_cfgs: dict[str, dict[str, Any]] = {}
    for key, rec in sorted(checkpoints.items()):
        st = rec.get("step")
        hier = rec.get("hierarchy", {})
        if st == "outer_eval":
            outer_ckpts[(str(hier["family"]), int(hier["origin"]), int(hier["seed"]))] = (key, rec)
        elif st == "validation_select_winner":
            w = (rec.get("result") or {}).get("winner") or {}
            if "config" in w:
                winner_cfgs[str(hier["family"])] = dict(w["config"])

    top7_rows: list[dict[str, Any]] = []
    feasibility_by_family: dict[str, Any] = {}
    max_oracle_diff = 0.0
    max_k5_alignment_diff = 0.0

    families = list(ctx.families) if ctx.families else sorted({f for f, _, _ in outer_ckpts.keys()})

    for fam in families:
        recovered_runs = 0
        expected_runs = len(ctx.outer_origins) * len(ctx.fit_seeds)
        recovery_sources: set[str] = set()
        missing_runs: list[dict[str, Any]] = []

        for orig in ctx.outer_origins:
            bundle = ctx.get_bundle(orig)
            outcomes = ctx.get_outcomes(orig)
            coh = ctx.get_cohort(orig)
            exp_coh_sha = ctx.get_expected_cohort_sha256(orig)
            if exp_coh_sha is None or coh.cohort_sha256 != exp_coh_sha:
                raise AlignmentVerificationError(f"A04 cohort_sha256 mismatch at origin {orig}.")

            c_idx = coh.selected_user_indices
            elig = bundle.eligible_candidates[c_idx]
            truth = outcomes.corrected_targets[c_idx]

            seed_p3_rows: list[dict[str, Any]] = []
            seed_ad_rows: list[dict[str, Any]] = []

            for seed in ctx.fit_seeds:
                entry = outer_ckpts.get((fam, orig, seed))
                if entry is None:
                    missing_runs.append({"origin": orig, "seed": seed, "reason": "outer_eval_checkpoint_missing"})
                    continue
                ckpt_key, rec = entry
                res = rec.get("result", {})
                if res.get("status") != "TRAINED":
                    missing_runs.append({"origin": orig, "seed": seed, "reason": f"status={res.get('status')}"})
                    continue

                scores: np.ndarray | None = None
                source = ""
                if fam == "hprr" and "hprr_scores_sha256" in res:
                    scores = ctx.load_working_array(f"{ckpt_key}__scores", str(res["hprr_scores_sha256"]))
                    source = "saved_working_array_hprr_scores"
                elif fam in winner_cfgs:
                    scores, source = _try_recover_baseline_from_cache(ctx, fam, winner_cfgs[fam], orig, seed)
                else:
                    source = "winner_config_not_found"

                if scores is None:
                    missing_runs.append({"origin": orig, "seed": seed, "reason": source})
                    continue

                if scores.shape != (len(c_idx), n_items):
                    raise AlignmentVerificationError(
                        f"Score shape mismatch for {fam}/{orig}/{seed}: got {scores.shape}, expected {(len(c_idx), n_items)}."
                    )

                # Mandatory K=5 alignment proof against saved outer_eval per-user metrics!
                pu_saved = ctx.load_working_array(ckpt_key, str(res["per_user_metrics_sha256"]))
                recs5 = scores_to_top5(scores, elig, top_n=5)
                pu_recomp5 = evaluate_vectorized(recs5, truth, category_codes, eligible_candidates=elig)
                k5_diff = float(np.max(np.abs(pu_recomp5 - pu_saved)))
                max_k5_alignment_diff = max(max_k5_alignment_diff, k5_diff)
                if k5_diff > alignment_tol:
                    if fam == "hprr":
                        raise AlignmentVerificationError(
                            f"HPRR score matrix alignment failed for {orig}/{seed}: K=5 max_abs_diff={k5_diff:.3e}"
                        )
                    missing_runs.append(
                        {"origin": orig, "seed": seed, "reason": f"cache_k5_consistency_failed:{k5_diff:.3e}"}
                    )
                    continue

                # Reconstruct eligible top-7 lists and evaluate against independent scalar oracle
                recs7 = scores_to_topk(scores, elig, top_k=7)
                pu7 = evaluate_vectorized_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                oracle7 = evaluate_independent_scalar_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                odiff = float(np.max(np.abs(pu7 - oracle7)))
                max_oracle_diff = max(max_oracle_diff, odiff)
                if odiff > alignment_tol:
                    raise AssertionError(f"Top-7 vectorized vs scalar oracle mismatch ({odiff:.3e}) for {fam}/{orig}/{seed}")

                sums = _summarize_top7_matrix(pu7, recs7, truth, n_items)
                recovered_runs += 1
                recovery_sources.add(source)

                for pop_scope, metrics_dict in sums.items():
                    row = {
                        "family": fam,
                        "configuration_id": str(res.get("configuration_id", "")),
                        "origin_date": int(orig),
                        "seed": str(seed),
                        "aggregation_level": "per_seed",
                        "population_scope": pop_scope,
                        "recovery_source": source,
                        "k5_alignment_max_abs_diff": k5_diff,
                        "scalar_oracle_max_abs_diff": odiff,
                        **metrics_dict,
                    }
                    top7_rows.append(row)
                    if pop_scope == "p3_all":
                        seed_p3_rows.append(row)
                    else:
                        seed_ad_rows.append(row)

            # Seed-averaged rows per origin when all seeds recovered
            for pop_scope, bucket in (("p3_all", seed_p3_rows), ("adopter_conditional", seed_ad_rows)):
                if len(bucket) == len(ctx.fit_seeds):
                    avg_row = {
                        "family": fam,
                        "configuration_id": bucket[0]["configuration_id"],
                        "origin_date": int(orig),
                        "seed": "mean_3_seeds",
                        "aggregation_level": "seed_mean",
                        "population_scope": pop_scope,
                        "recovery_source": ";".join(sorted({r["recovery_source"] for r in bucket})),
                        "k5_alignment_max_abs_diff": float(max(r["k5_alignment_max_abs_diff"] for r in bucket)),
                        "scalar_oracle_max_abs_diff": float(max(r["scalar_oracle_max_abs_diff"] for r in bucket)),
                        "n_users": int(bucket[0]["n_users"]),
                        "empty_truth_users": int(bucket[0]["empty_truth_users"]),
                    }
                    for m_col in ("precision@7", "recall@7", "ndcg@7", "map@7", "hitrate@7", "mean_list_length", "coverage"):
                        avg_row[m_col] = float(np.mean([r[m_col] for r in bucket]))
                    top7_rows.append(avg_row)

        feasibility_by_family[fam] = {
            "winning_configuration_id": str(winner_cfgs.get(fam, {}).get("configuration_id", "")),
            "expected_runs": expected_runs,
            "recovered_without_retraining_runs": recovered_runs,
            "missing_runs_count": len(missing_runs),
            "fully_recoverable_without_retraining": recovered_runs == expected_runs,
            "recovery_sources": sorted(recovery_sources),
            "requires_lot_b_b03_regeneration": recovered_runs < expected_runs,
            "minimal_b03_refits_needed": len(missing_runs),
            "missing_run_details": missing_runs,
        }

    top7_df = pd.DataFrame(top7_rows)
    feasibility = json_safe(
        {
            "status": "PASS",
            "task": "A04_TOP7_METRICS_AND_RECOVERY_FEASIBILITY",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "catalog_size": n_items,
            "ap7_denominator_convention": (
                "AP@7 divides sum of precisions at hit ranks 1..len(list) by min(7, |R_u|). "
                "When |R_u| > 7, min(7, |R_u|) = 7 ensures AP@7 remains bounded in [0, 1]. "
                "When |R_u| == 0, all five relevance metrics contribute 0.0 to the P3 mean; "
                "adopter-conditional means (|R_u| > 0) are reported separately."
            ),
            "kaggle_leaderboard_non_comparability_notice": (
                "MAP@7 under this protocol is NOT directly comparable to the official Kaggle Santander "
                "Product Recommendation leaderboard: the evaluation horizon (4 months vs 1 month), "
                "candidate mask (strict ownership-only three-state eligibility), and cohort definition "
                "(P3 cutoff-defined 10,000-user sample vs full Kaggle test population) all differ."
            ),
            "k5_alignment_max_abs_diff": max_k5_alignment_diff,
            "scalar_oracle_max_abs_diff": max_oracle_diff,
            "total_b03_refits_needed_for_all_8_families": int(
                sum(v["minimal_b03_refits_needed"] for v in feasibility_by_family.values())
            ),
            "per_family": feasibility_by_family,
        }
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_csv(out_dir / "TOP7_METRICS.csv", top7_df)
        atomic_write_json(out_dir / "TOP7_RECOVERY_FEASIBILITY.json", feasibility)

    return {
        "top7_df": top7_df,
        "feasibility": feasibility,
    }
