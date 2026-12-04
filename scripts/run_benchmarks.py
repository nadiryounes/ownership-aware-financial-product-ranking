#!/usr/bin/env python3
"""Progressive multi-scale representative benchmarks for DIGITAL-4739767 (Mission 04C, fixes M04-12).

Measures REAL pipeline operations (zero proxy random-array merges):
- Panel normalization, 3-state transition reconstruction, AsOfBundle construction,
- CSR / Item-CF / Cluster-Item-CF,
- ALS (reference_cpu vs batched_cpu, plus batched_cuda when --with-cuda on ENSET),
- Blocked cosine neighbors (exact-k with exclude_self_before_topk=True, plus sklearn/CUDA),
- REAL HPRR feature extraction (build_hprr_feature_frame) + LogisticRegression.fit + AuxiliaryModelCache reuse,
- REAL GradientBoostingRanker fit & scoring,
- REAL calendar-masked SequentialGRURanker fit & scoring (NumPy locally, PyTorch/CUDA on ENSET),
- Scoring, MC-NBA & MMR reranking, vectorized + scalar metrics, and paired inference.

Scales:
- smoke (1,024 users), medium (4,096 users): runnable locally on macOS CPU.
- large_cpu (25,000 users), representative_enset (100,000 users, overrideable via --n-users 200000): ENSET Mission 05.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.cohorts import build_p3_cohort
from digital_4739767_m4.evaluation import (
    evaluate_independent_scalar,
    evaluate_vectorized,
    paired_inference,
)
from digital_4739767_m4.models import (
    AuxiliaryModelCache,
    ClusterItemCFModel,
    GradientBoostingRanker,
    HPRRConfig,
    ImplicitALSModel,
    ItemCFModel,
    RevisedHPRRModel,
    SequentialGRURanker,
    build_hprr_ablation_config,
)
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
)
from digital_4739767_m4.neighbors_blocked import (
    BlockedNeighborConfig,
    blocked_cosine_neighbors,
    compare_neighbor_implementations,
)
from digital_4739767_m4.pipeline_runner import (
    generate_synthetic_panel,
    normalize_santander_chunk,
    scores_to_top5,
)
from digital_4739767_m4.policies import apply_mc_nba_policy, apply_mmr_policy
from digital_4739767_m4.temporal_panel import (
    build_as_of_bundle,
    classify_panel_transitions,
    extract_horizon_outcomes,
)


SCALE_PRESETS: dict[str, dict] = {
    "smoke": {"n_users": 1024, "n_products": 12, "n_queries": 256, "max_pos": 1200, "gru_epochs": 2},
    "medium": {"n_users": 4096, "n_products": 24, "n_queries": 512, "max_pos": 4000, "gru_epochs": 2},
    "large_cpu": {"n_users": 25000, "n_products": 24, "n_queries": 2000, "max_pos": 10000, "gru_epochs": 3},
    "representative_enset": {"n_users": 100000, "n_products": 24, "n_queries": 10000, "max_pos": 50000, "gru_epochs": 5},
}


def _rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_val = int(r) if platform.system() == "Darwin" else int(r * 1024)
    return round(bytes_val / (1024 ** 2), 2)


_CUDA_INITIALIZED_DEVICES: set[int] = set()


def _ensure_cuda_initialized(device_idx: int = 0) -> None:
    """Explicitly initialize CUDA and allocator on device_idx before calling reset_peak_memory_stats (OPT-A07)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--with-cuda requested but PyTorch/CUDA is unavailable in this environment.")
    if device_idx not in _CUDA_INITIALIZED_DEVICES:
        torch.cuda.init()
        torch.cuda.set_device(device_idx)
        _ = torch.zeros(1, device=f"cuda:{device_idx}", dtype=torch.float32)
        torch.cuda.synchronize(device_idx)
        _CUDA_INITIALIZED_DEVICES.add(device_idx)


def _vram_mib(*, track_cuda: bool = False, device_idx: int = 0) -> float | None:
    if not track_cuda:
        return None
    import torch

    if not torch.cuda.is_initialized():
        return None
    return round(torch.cuda.max_memory_allocated(device_idx) / (1024 ** 2), 2)


def _measure(
    fn: Callable[[], dict],
    n_units: int = 1,
    *,
    track_cuda: bool = False,
    device_idx: int = 0,
) -> tuple[dict, dict]:
    if track_cuda:
        import torch

        _ensure_cuda_initialized(device_idx)
        torch.cuda.reset_peak_memory_stats(device_idx)
        torch.cuda.synchronize(device_idx)
    rss_before = _rss_mib()
    t0 = time.perf_counter()
    c0 = time.process_time()
    out = fn()
    if track_cuda:
        import torch

        torch.cuda.synchronize(device_idx)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    rss_after = _rss_mib()
    perf = {
        "wall_seconds": round(wall, 4),
        "cpu_seconds": round(cpu, 4),
        "throughput_units_per_sec": round(n_units / max(wall, 1e-9), 2),
        "n_units": int(n_units),
        "peak_rss_mib_before": rss_before,
        "peak_rss_mib_after": rss_after,
        "peak_vram_mib": _vram_mib(track_cuda=track_cuda, device_idx=device_idx),
    }
    return out, perf


def _csr_nbytes(m: sparse.csr_matrix) -> int:
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


def run_benchmark_scale(scale: str, n_users_override: int | None, with_cuda: bool, seed: int = 42) -> dict:
    preset = dict(SCALE_PRESETS[scale])
    if n_users_override is not None:
        preset["n_users"] = int(n_users_override)
    n_users = preset["n_users"]
    n_products = preset["n_products"]
    n_queries = min(preset["n_queries"], n_users)

    # OPT-A07: In CPU-only mode (--with-cuda False), never import torch or initialize CUDA!
    if with_cuda:
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError("--with-cuda requested but PyTorch is not installed.")
        _ensure_cuda_initialized(0)

    stages: dict[str, dict] = {}

    # 1. Synthetic panel generation (8 consecutive months: Jan..Aug 2015 -> mature origin Mar + val Jul)
    gen_box: dict = {}

    def _step_gen():
        panel, products_df, pids = generate_synthetic_panel(
            n_users=n_users, n_products=n_products, start_date=20150128, end_date=20151128, seed=seed
        )
        gen_box["panel"] = panel
        gen_box["products_df"] = products_df
        gen_box["pids"] = pids
        return {
            "n_rows": int(len(panel)),
            "n_users": n_users,
            "n_products": n_products,
            "panel_memory_mib": round(float(panel.memory_usage(deep=True).sum()) / (1024 ** 2), 2),
        }

    meta, perf = _measure(_step_gen, n_units=n_users)
    stages["1_panel_generation"] = {**perf, **meta}
    panel = gen_box["panel"]
    products_df = gen_box["products_df"]
    pids = gen_box["pids"]

    # 2. Schema normalization (real Santander normalization code path)
    _, perf = _measure(
        lambda: {"rows_normalized": int(len(normalize_santander_chunk(panel, product_ids=pids)))},
        n_units=len(panel),
    )
    stages["2_schema_normalization"] = perf

    # 3. 3-state transition reconstruction
    trans_box: dict = {}

    def _step_trans():
        ev, summ = classify_panel_transitions(panel, pids, max_date=20150728)
        trans_box["n_events"] = len(ev)
        return {"events": int(len(ev)), "certain_acquisitions": int(summ.certain_acquisitions)}

    meta, perf = _measure(_step_trans, n_units=len(panel))
    stages["3_transition_reconstruction"] = {**perf, **meta}

    # 4. AsOfBundle construction + Horizon outcomes
    b_box: dict = {}

    def _step_bundles():
        b_mar = build_as_of_bundle(panel, 20150328, pids)
        o_mar = extract_horizon_outcomes(panel, b_mar, horizon_months=4)
        b_jul = build_as_of_bundle(panel, 20150728, pids)
        o_jul = extract_horizon_outcomes(panel, b_jul, horizon_months=4)
        coh_jul = build_p3_cohort(b_jul, max_users=n_queries, cohort_seed=20261130)
        b_box.update({"b_mar": b_mar, "o_mar": o_mar, "b_jul": b_jul, "o_jul": o_jul, "coh": coh_jul})
        return {
            "jul_users": len(b_jul.customer_ids),
            "jul_cohort_users": len(coh_jul.selected_user_indices),
            "interaction_csr_kib": round(_csr_nbytes(b_jul.interaction_matrix) / 1024.0, 2),
            "combined_features_kib": round(_csr_nbytes(b_jul.combined_features) / 1024.0, 2),
        }

    meta, perf = _measure(_step_bundles, n_units=n_users)
    stages["4_as_of_bundle_and_outcomes"] = {**perf, **meta}
    b_mar, o_mar, b_jul, o_jul, coh = b_box["b_mar"], b_box["o_mar"], b_box["b_jul"], b_box["o_jul"], b_box["coh"]
    q_idx = coh.selected_user_indices

    # 5. Item-CF & Cluster-Item-CF
    def _step_cf():
        m1 = ItemCFModel(shrinkage=10.0).fit(b_jul)
        _ = m1.score_batch(q_idx)
        m2 = ClusterItemCFModel(clusters=5, min_cluster_users=20, shrinkage=10.0, random_state=seed).fit(b_jul)
        _ = m2.score_batch(q_idx)
        return {"item_cf_nnz": int(b_jul.interaction_matrix.nnz)}

    meta, perf = _measure(_step_cf, n_units=len(q_idx))
    stages["5_item_cf_and_cluster_item_cf"] = {**perf, **meta}

    # 6. Implicit ALS solvers (reference_cpu vs batched_cpu vs optional batched_cuda)
    als_ref_scores = {}

    def _step_als_ref():
        m = ImplicitALSModel(factors=16, iterations=5, random_state=seed, solver_mode="reference_cpu").fit(b_jul)
        als_ref_scores["ref"] = m.score_batch(q_idx)
        return {"max_normal_eq_residual": m.max_normal_eq_residual_}

    meta, perf = _measure(_step_als_ref, n_units=len(b_jul.customer_ids))
    stages["6a_als_reference_cpu"] = {**perf, **meta}

    def _step_als_batched():
        m = ImplicitALSModel(factors=16, iterations=5, random_state=seed, solver_mode="batched_cpu").fit(b_jul)
        sc = m.score_batch(q_idx)
        return {
            "max_abs_diff_vs_ref": float(np.max(np.abs(sc - als_ref_scores["ref"]))),
            "max_normal_eq_residual": m.max_normal_eq_residual_,
        }

    meta, perf = _measure(_step_als_batched, n_units=len(b_jul.customer_ids))
    stages["6b_als_batched_cpu"] = {**perf, **meta}

    if with_cuda:
        def _step_als_cuda():
            m = ImplicitALSModel(factors=16, iterations=5, random_state=seed, solver_mode="batched_cuda").fit(b_jul)
            sc = m.score_batch(q_idx)
            return {
                "max_abs_diff_vs_ref": float(np.max(np.abs(sc - als_ref_scores["ref"]))),
                "max_normal_eq_residual": m.max_normal_eq_residual_,
            }

        meta, perf = _measure(_step_als_cuda, n_units=len(b_jul.customer_ids), track_cuda=True)
        stages["6c_als_batched_cuda"] = {**perf, **meta}
    else:
        stages["6c_als_batched_cuda"] = {"status": "NOT_EXECUTED_LOCALLY_NO_CUDA"}

    # 7. Blocked cosine neighbors (exact-k with exclude_self_before_topk=True, adaptive blocks)
    from digital_4739767_m4.neighbors_blocked import auto_tune_neighbor_blocks

    cat_codes_bench = pd.Categorical(products_df["category"].astype(str)).codes.astype(np.int32)
    nb_cpu_box: dict = {}

    def _step_nb_cpu():
        qb, rb, mcap = auto_tune_neighbor_blocks(b_jul.combined_features.shape[0], len(q_idx), device="numpy", dtype="float64")
        cfg = BlockedNeighborConfig(
            n_neighbors=50, exclude_self_before_topk=True, query_block=qb, ref_block=rb, max_block_memory_bytes=mcap, dtype="float64", device="numpy"
        )
        d, idx = blocked_cosine_neighbors(b_jul.combined_features, q_idx, cfg)
        nb_cpu_box["d"], nb_cpu_box["idx"] = d, idx
        out_m = {
            "shape": list(idx.shape),
            "query_block": qb,
            "ref_block": rb,
            "self_in_neighbors": int((idx == q_idx[:, None]).sum()),
        }
        if n_users <= 4096:
            sub_q = q_idx[: min(64, len(q_idx))]
            cmp = compare_neighbor_implementations(
                b_jul.combined_features.toarray(),
                sub_q,
                b_jul.interaction_matrix.toarray(),
                ~b_jul.eligible_candidates[sub_q],
                cat_codes_bench,
                n_neighbors=25,
            )
            out_m["oracle_distance_max_error"] = cmp["cpu_vs_oracle_distance_max_error"]
            out_m["oracle_gate_pass"] = cmp["gate_pass"]
            out_m["vs_sklearn_propensity_max_error"] = cmp["cpu_vs_historical_sklearn"]["propensity_max_error"]
        return out_m

    meta, perf = _measure(_step_nb_cpu, n_units=len(q_idx))
    stages["7a_blocked_neighbors_cpu_f64"] = {**perf, **meta}

    if with_cuda:
        def _step_nb_cuda():
            qb, rb, mcap = auto_tune_neighbor_blocks(b_jul.combined_features.shape[0], len(q_idx), device="cuda", dtype="float64")
            cfg = BlockedNeighborConfig(
                n_neighbors=50, exclude_self_before_topk=True, query_block=qb, ref_block=rb, max_block_memory_bytes=mcap, dtype="float64", device="cuda"
            )
            d, idx = blocked_cosine_neighbors(b_jul.combined_features, q_idx, cfg)
            return {
                "shape": list(idx.shape),
                "query_block": qb,
                "ref_block": rb,
                "self_in_neighbors": int((idx == q_idx[:, None]).sum()),
                "cuda_vs_cpu_ids_exact_equal": bool(np.array_equal(idx, nb_cpu_box["idx"])),
                "cuda_vs_cpu_distance_max_abs_diff": float(np.max(np.abs(d - nb_cpu_box["d"]))),
            }

        meta, perf = _measure(_step_nb_cuda, n_units=len(q_idx), track_cuda=True)
        stages["7b_blocked_neighbors_cuda_f64"] = {**perf, **meta}
    else:
        stages["7b_blocked_neighbors_cuda_f64"] = {"status": "NOT_EXECUTED_LOCALLY_NO_CUDA"}

    # 8. REAL HPRR feature extraction + Logistic fit + AuxiliaryModelCache reuse savings
    hprr_box: dict = {}
    cache = AuxiliaryModelCache()
    ns_cfg = NegativeSamplingConfig(
        mode="corrected_temporal",
        negatives_per_positive=4,
        max_positive_pairs=preset["max_pos"],
        exclude_censored_horizons=True,
        require_exact_origin_snapshot=True,
        random_state=seed,
    )
    sup_pairs, sup_diag = sample_multi_origin_corrected_temporal([(b_mar, o_mar)], ns_cfg, fit_cutoff_date=20150728)
    sup_bundles = {20150328: b_mar}

    def _step_hprr_cold():
        cfg = HPRRConfig(
            mode="full",
            neighbors=50,
            als_solver_mode="batched_cuda" if with_cuda else "batched_cpu",
            neighbor_backend="blocked_revised_cuda" if with_cuda else "blocked_revised_cpu",
            random_state=seed,
        )
        m = RevisedHPRRModel(cfg).fit(b_jul, sup_pairs, supervised_bundles=sup_bundles, aux_cache=cache)
        sc = m.score_batch(q_idx)
        hprr_box["hprr_scores"] = sc
        hprr_box["base_cfg"] = cfg
        return {
            "supervised_rows": int(len(sup_pairs)),
            "features_count": len(m.feature_names_),
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
        }

    meta, perf_cold = _measure(_step_hprr_cold, n_units=max(1, len(sup_pairs)), track_cuda=with_cuda)
    stages["8a_real_hprr_cold_cache"] = {**perf_cold, **meta}

    def _step_hprr_warm():
        ab_cfg = build_hprr_ablation_config("drop_als", hprr_box["base_cfg"])
        m = RevisedHPRRModel(ab_cfg).fit(b_jul, sup_pairs, supervised_bundles=sup_bundles, aux_cache=cache)
        _ = m.score_batch(q_idx)
        return {"ablation": "drop_als", "cache_hits": cache.hits, "cache_misses": cache.misses}

    meta, perf_warm = _measure(_step_hprr_warm, n_units=max(1, len(sup_pairs)), track_cuda=with_cuda)
    perf_warm["cache_speedup_ratio"] = round(perf_cold["wall_seconds"] / max(perf_warm["wall_seconds"], 1e-6), 2)
    stages["8b_real_hprr_warm_cache_ablation"] = {**perf_warm, **meta}

    # 9. REAL GBDT ranker
    gbdt_box: dict = {}

    def _step_gbdt():
        m = GradientBoostingRanker(backend="hist_gbdt", max_iter=30, max_leaf_nodes=15, random_state=seed)
        m.fit(b_jul, sup_pairs, supervised_bundles=sup_bundles, hprr_aux_config=hprr_box["base_cfg"], aux_cache=cache)
        gbdt_box["scores"] = m.score_batch(q_idx)
        return {"supervised_rows": int(len(sup_pairs)), "backend": m.backend}

    meta, perf = _measure(_step_gbdt, n_units=max(1, len(sup_pairs)))
    stages["9_real_gradient_boosting"] = {**perf, **meta}

    # 10. REAL calendar-masked Sequential GRU (NumPy locally; PyTorch CUDA on ENSET)
    torch_avail = importlib.util.find_spec("torch") is not None

    def _step_gru():
        backend = "pytorch" if with_cuda else ("pytorch" if torch_avail else "numpy_reference")
        dev = "cuda" if with_cuda else "cpu"
        m = SequentialGRURanker(
            embedding_dim=16,
            hidden_dim=16,
            max_epochs=preset["gru_epochs"],
            batch_size=256,
            min_history_months=2,
            random_state=seed,
            backend=backend,
            device=dev,
        ).fit(b_jul, [(b_mar, o_mar)])
        _, fb = m.score_batch(q_idx)
        return {
            "backend": m.resolved_backend_,
            "device": dev,
            "trained_sequence_users": m.n_trained_sequence_users_,
            "cold_start_fallback_rate": round(float(fb.mean()), 4),
        }

    meta, perf = _measure(_step_gru, n_units=len(q_idx), track_cuda=with_cuda)
    stages["10_real_sequential_gru"] = {**perf, **meta}

    # 11. Scoring, MC-NBA & MMR reranking, metrics + scalar oracle + paired inference
    hprr_sc = hprr_box["hprr_scores"]
    gbdt_sc = gbdt_box["scores"]
    elig = b_jul.eligible_candidates[q_idx]
    truth = o_jul.corrected_targets[q_idx]
    cat_codes = pd.Categorical(products_df["category"].astype(str)).codes.astype(np.int32)
    prof_sub = b_jul.profiles.iloc[q_idx].reset_index(drop=True)

    rec_box: dict = {}

    def _step_policies():
        r_pure = scores_to_top5(hprr_sc, elig, top_n=5)
        r_gbdt = scores_to_top5(gbdt_sc, elig, top_n=5)
        p_mc = apply_mc_nba_policy(
            hprr_sc, elig, products_df, value_weight=0.2, apply_age_rules=True, profiles_df=prof_sub, product_ids=pids
        )
        p_mmr = apply_mmr_policy(
            hprr_sc, elig, products_df, mmr_lambda=0.5, apply_age_rules=True, profiles_df=prof_sub, product_ids=pids
        )
        rec_box.update({"r_pure": r_pure, "r_gbdt": r_gbdt})
        return {
            "mc_short_lists": p_mc.short_list_count,
            "mmr_short_lists": p_mmr.short_list_count,
        }

    meta, perf = _measure(_step_policies, n_units=len(q_idx))
    stages["11_scoring_and_reranking_mc_nba_mmr"] = {**perf, **meta}

    def _step_eval_stats():
        v1 = evaluate_vectorized(rec_box["r_pure"], truth, cat_codes, eligible_candidates=elig)
        v2 = evaluate_vectorized(rec_box["r_gbdt"], truth, cat_codes, eligible_candidates=elig)
        oracle = evaluate_independent_scalar(rec_box["r_pure"], truth, cat_codes, eligible_candidates=elig)
        max_diff = float(np.max(np.abs(v1 - oracle)))
        inf = paired_inference(v1[:, 2] - v2[:, 2], seed=42, bootstrap=200, permutations=500)
        return {"oracle_max_abs_diff": max_diff, "paired_ndcg5_delta": round(inf["delta"], 6)}

    meta, perf = _measure(_step_eval_stats, n_units=len(q_idx))
    stages["12_metrics_oracle_and_paired_inference"] = {**perf, **meta}

    return {
        "scale": scale,
        "n_users": n_users,
        "n_products": n_products,
        "n_queries": len(q_idx),
        "with_cuda": with_cuda,
        "stages": stages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DIGITAL-4739767 Mission 04C Representative Benchmarks")
    parser.add_argument(
        "--scales",
        nargs="+",
        choices=list(SCALE_PRESETS.keys()),
        default=["smoke", "medium"],
    )
    parser.add_argument("--n-users", type=int, default=None, help="Optional override for single-scale runs.")
    parser.add_argument("--with-cuda", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "SYNTHETIC_BENCHMARK_CPU.json")
    args = parser.parse_args()

    results = {
        "executed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cuda_executed": bool(args.with_cuda),
        "note": (
            "Synthetic benchmark measuring REAL pipeline components (zero real Santander records). "
            "Large/representative ENSET benchmarks (25k/100k/200k + CUDA) are scheduled for Mission 05 on gpu-a10-1-2."
        ),
        "runs": {},
    }
    for sc in args.scales:
        override = args.n_users if len(args.scales) == 1 else None
        results["runs"][sc] = run_benchmark_scale(sc, override, with_cuda=args.with_cuda)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "PASS", "output": str(args.output), "scales": args.scales}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
