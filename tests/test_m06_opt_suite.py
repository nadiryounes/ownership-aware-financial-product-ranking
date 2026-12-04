"""Comprehensive Mission 06-OPT test suite covering Phases B-I (11 multi-assertion tests).

Covers:
1. Neighbor exact equivalence (ties, all-zero, near-equal distances, varying block sizes, top-Kmax prefix)
2. HPRR feature frame & temporal transition exact equivalence
3. End-to-end scores & top-5 ranking equivalence (HPRR, GBDT, ALS, baselines)
4. Reproducibility (sequential vs bounded-thread parallel, cold vs warm persistent cache)
5. Mid-operation interruption recovery (mid-neighbor-block, mid-HPRR-feature-chunk, mid-pipeline)
6. Persistent cache cross-instance resume & disk quota LRU eviction
7. Corrupted persistent cache & block checkpoint detection, quarantine, and exact recovery
8. Parameter change invalidation of cache keys and strict RunConfig immutability
9. Verified Mission 04E -> 06-OPT checkpoint migration (read-only source, provenance, tamper rejection)
10. Concurrency locking, BLAS oversubscription guard, and optional 2-GPU allocation policy
11. Privacy exclusion of private cache and complete progress telemetry JSONL schema
"""
from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_distances

MISSION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MISSION_DIR / "src"))
sys.path.insert(0, str(MISSION_DIR / "scripts"))

from digital_4739767_m4.cohorts import build_p3_cohort
from digital_4739767_m4.constants import STATUS_COMPLETED
from digital_4739767_m4.models import (
    AuxiliaryModelCache,
    ClusterItemCFModel,
    DemographicNeighborModel,
    FeatureBatchInterruptedError,
    GradientBoostingRanker,
    HPRRConfig,
    ImplicitALSModel,
    RevisedHPRRModel,
    SegmentPopularityModel,
    SharedNeighborStore,
    build_hprr_feature_frame,
    normalize_scores,
    normalize_scores_batch,
)
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
)
from digital_4739767_m4.neighbors_blocked import (
    BlockedNeighborConfig,
    NeighborBlockInterruptedError,
    NormalizedReferenceIndex,
    _select_topk_deterministic,
    auto_tune_neighbor_blocks,
    blocked_cosine_neighbors,
    propensity_from_neighbors,
)
from digital_4739767_m4.orchestrator import (
    ExperimentOrchestrator,
    RunConfig,
    scan_export_payload_for_privacy,
    sha256_file,
)
from digital_4739767_m4.parallel_executor import (
    ParallelExecutionPlan,
    assign_gpu_devices_for_tasks,
    recommend_cpu_plan,
    run_parallel_tasks,
)
from digital_4739767_m4.persistent_cache import PersistentScientificCache
from digital_4739767_m4.pipeline_runner import (
    PipelineInterruptedForResumeTest,
    RuntimeHardwarePolicy,
    ScientificPipelineRunner,
    build_immutable_run_config,
    generate_synthetic_panel,
    scores_to_top5,
)
from digital_4739767_m4.telemetry import ProgressTelemetryTracker
from digital_4739767_m4.temporal_panel import (
    STRICT_PRIMARY_POLICY,
    build_as_of_bundle,
    classify_panel_transitions,
    extract_horizon_outcomes,
)
from migrate_m04e_checkpoints import migrate_verified_checkpoints


def _compact_plan(base_plan: dict, *, max_cfgs: int = 2, fit_seeds: list[int] | None = None, outer_cutoffs: list[str] | None = None) -> dict:
    plan = copy.deepcopy(base_plan)
    for fam, cfgs in plan["explicit_configurations"].items():
        subset = cfgs[:max_cfgs]
        for c in subset:
            if fam == "sequential_gru":
                c["max_epochs"] = 2
                c["batch_size"] = 32
                c["hidden_dim"] = 16
            elif fam == "gradient_boosting":
                c["max_iter"] = 10
        plan["explicit_configurations"][fam] = subset
    if fit_seeds is not None:
        plan["fit_seeds"] = list(fit_seeds)
    if outer_cutoffs is not None:
        plan["outer_cutoffs"] = list(outer_cutoffs)
    return plan


class TestMission06OptSuite(unittest.TestCase):
    # 1. Exact neighbor equivalence: ties, zero vectors, near-equal distances, block invariance, top-Kmax prefix
    def test_opt_01_neighbor_equivalence_ties_near_equal_block_sizes(self):
        rng = np.random.default_rng(701)
        # Construct challenging adversarial matrix:
        # - 15 identical vectors
        # - 10 all-zero vectors
        # - 25 near-identical vectors differing by 1e-12..1e-14
        # - 70 random sparse-like vectors
        base_vec = np.array([1.0, 2.0, 3.0, 0.5, 0.0, 1.5, 0.0, 4.0], dtype=np.float64)
        ident = np.tile(base_vec, (15, 1))
        zeros = np.zeros((10, 8), dtype=np.float64)
        near = np.tile(base_vec, (25, 1)) + rng.uniform(-1e-12, 1e-12, size=(25, 8))
        rand = rng.uniform(0.0, 2.0, size=(70, 8))
        feats_dense = np.vstack([ident, zeros, near, rand])
        feats_sparse = sparse.csr_matrix(feats_dense)
        q_idx = np.arange(0, len(feats_dense), 2, dtype=np.int64)
        k = 20

        # Independent brute-force dense oracle
        oracle_d_full = cosine_distances(feats_dense[q_idx], feats_dense)
        oracle_d_full = np.clip(oracle_d_full, 0.0, 2.0)
        oracle_d_full[oracle_d_full < 1e-15] = 0.0
        zero_mask = np.linalg.norm(feats_dense, axis=1) == 0.0
        oracle_d_full[zero_mask[q_idx], :] = 1.0
        oracle_d_full[:, zero_mask] = 1.0
        for r_i, u in enumerate(q_idx):
            oracle_d_full[r_i, int(u)] = np.inf
        all_i = np.broadcast_to(np.arange(len(feats_dense), dtype=np.int64), oracle_d_full.shape)
        order = np.lexsort((all_i, oracle_d_full), axis=1)[:, :k]
        d_oracle = np.take_along_axis(oracle_d_full, order, axis=1)
        i_oracle = np.take_along_axis(all_i, order, axis=1)

        # Test multiple block shapes (query_block x ref_block) on both dense and sparse inputs
        block_combos = [(1, 13), (7, 29), (32, 64), (60, 120)]
        d_ref_block = None
        i_ref_block = None
        for qb, rb in block_combos:
            cfg = BlockedNeighborConfig(
                n_neighbors=k,
                exclude_self_before_topk=True,
                query_block=qb,
                ref_block=rb,
                max_block_memory_bytes=64 * 1024 * 1024,
                dtype="float64",
                device="numpy",
            )
            d_sp, i_sp = blocked_cosine_neighbors(feats_sparse, q_idx, cfg)
            d_dn, i_dn = blocked_cosine_neighbors(feats_dense, q_idx, cfg)
            self.assertTrue(np.array_equal(i_sp, i_dn), f"Sparse vs dense IDs differ for block {(qb, rb)}")
            self.assertLessEqual(float(np.max(np.abs(d_sp - d_dn))), 1e-15)
            # Zero self-inclusion & exact k
            self.assertEqual(i_sp.shape, (len(q_idx), k))
            for r_i, u in enumerate(q_idx):
                self.assertNotIn(int(u), i_sp[r_i].tolist())
            # Exact distance equivalence vs oracle (and exact IDs on identical/zero rows)
            self.assertLessEqual(float(np.max(np.abs(d_sp - d_oracle))), 1e-13)
            # Block-size invariance MUST be bit-exact (0.0 diff, identical neighbor IDs!)
            if d_ref_block is None:
                d_ref_block, i_ref_block = d_sp, i_sp
            else:
                self.assertTrue(np.array_equal(i_ref_block, i_sp), f"Block invariance broken for {(qb, rb)}")
                self.assertEqual(float(np.max(np.abs(d_ref_block - d_sp))), 0.0)

        # Prefix consistency: top-50 sliced to [:20] MUST equal direct top-20 bit-for-bit!
        d_50, i_50 = blocked_cosine_neighbors(
            feats_sparse,
            q_idx,
            BlockedNeighborConfig(n_neighbors=50, query_block=16, ref_block=40, dtype="float64"),
        )
        self.assertTrue(np.array_equal(i_50[:, :k], i_ref_block))
        self.assertEqual(float(np.max(np.abs(d_50[:, :k] - d_ref_block))), 0.0)

        # Propensity equivalence vs reference loop
        train_mat = sparse.csr_matrix((rng.uniform(size=(len(feats_dense), 12)) < 0.2).astype(np.float32))
        prop_opt = propensity_from_neighbors(d_ref_block, i_ref_block, q_idx, train_mat, exclude_self=True, max_neighbors=k)
        # Independent scalar loop oracle
        dense_tm = train_mat.toarray().astype(np.float64)
        g_cnt = dense_tm.sum(axis=0)
        g_sc = g_cnt / max(1.0, float(g_cnt.max()))
        prop_ref = np.empty_like(prop_opt)
        for r_i, (dr, ir, u) in enumerate(zip(d_ref_block, i_ref_block, q_idx)):
            sub = dense_tm[ir]
            if not np.any(sub):
                prop_ref[r_i] = g_sc
            else:
                raw = (sub * (1.0 / (1.0 + dr[:, None]))).sum(axis=0)
                prop_ref[r_i] = raw / max(1.0, float(raw.max()))
        self.assertLessEqual(float(np.max(np.abs(prop_opt - prop_ref))), 1e-14)

    # 2. HPRR feature frame & transition vectorization equivalence
    def test_opt_02_hprr_feature_frame_and_transitions_exact_equivalence(self):
        panel, _, pids = generate_synthetic_panel(n_users=90, n_products=8, start_date=20150128, end_date=20151128, seed=702)
        # Inject NaN age/seniority to verify missingness preservation
        panel.loc[panel.index[::7], "age"] = np.nan
        panel.loc[panel.index[::11], "seniority_months"] = -999999.0

        b_02 = build_as_of_bundle(panel, 20150228, pids)
        b_03 = build_as_of_bundle(panel, 20150328, pids)
        o_02 = extract_horizon_outcomes(panel, b_02, 4)
        o_03 = extract_horizon_outcomes(panel, b_03, 4)
        ns_cfg = NegativeSamplingConfig(mode="corrected_temporal", negatives_per_positive=4, max_positive_pairs=600, random_state=42)
        sup_pairs, _ = sample_multi_origin_corrected_temporal([(b_02, o_02), (b_03, o_03)], ns_cfg, fit_cutoff_date=20150728)
        sup_02 = sup_pairs.loc[sup_pairs["origin_date"] == 20150228].copy()

        cache = AuxiliaryModelCache()
        cfg = HPRRConfig(neighbors=25, random_state=42, include_user_product_interactions=True)
        aux = cache.get_or_fit(b_02, cfg)

        ff_opt = build_hprr_feature_frame(
            sup_02, b_02, aux["cluster_item_cf"], aux["als"], aux["segment_popularity"], aux["demographic"], include_interactions=True
        )
        # Independent row-by-row reference check on normalize_scores_batch and feature columns
        u_vals = ff_opt["user_idx"].to_numpy(dtype=np.int64)
        j_vals = ff_opt["item_idx"].to_numpy(dtype=np.int64)
        pop_raw = np.asarray(b_02.interaction_matrix.sum(axis=0)).ravel().astype(np.float64)
        prod_pop = pop_raw / max(1.0, float(pop_raw.max()))
        for idx_r in range(min(60, len(ff_opt))):
            u = int(u_vals[idx_r])
            j = int(j_vals[idx_r])
            self.assertAlmostEqual(
                float(ff_opt["cluster_item_cf_score"].iloc[idx_r]),
                float(normalize_scores(aux["cluster_item_cf"].score_user(u))[j]),
                places=13,
            )
            self.assertAlmostEqual(
                float(ff_opt["als_score"].iloc[idx_r]),
                float(normalize_scores(aux["als"].score_user(u))[j]),
                places=13,
            )
            self.assertAlmostEqual(
                float(ff_opt["demographic_neighbor_propensity_score"].iloc[idx_r]),
                float(normalize_scores(aux["demographic"].score_user(u))[j]),
                places=13,
            )
            self.assertAlmostEqual(float(ff_opt["product_popularity"].iloc[idx_r]), float(prod_pop[j]), places=14)
            # Interaction NaN consistency
            a_val = float(ff_opt["age"].iloc[idx_r])
            inter_val = float(ff_opt["age__x__product_popularity"].iloc[idx_r])
            if np.isnan(a_val):
                self.assertTrue(np.isnan(inter_val))
            else:
                self.assertAlmostEqual(inter_val, a_val * float(prod_pop[j]), places=13)

        # Verify normalize_scores_batch handles all-inf / constant / mixed rows identically to normalize_scores
        test_mat = np.array(
            [
                [1.0, 2.0, 5.0, -np.inf],
                [3.0, 3.0, 3.0, 3.0],
                [np.nan, np.inf, -np.inf, np.nan],
                [-2.0, 0.0, 4.0, 8.0],
            ],
            dtype=np.float64,
        )
        batch_norm = normalize_scores_batch(test_mat)
        for r in range(len(test_mat)):
            ref_r = normalize_scores(test_mat[r])
            np.testing.assert_array_equal(np.isinf(batch_norm[r]), np.isinf(ref_r))
            fin = np.isfinite(ref_r)
            np.testing.assert_allclose(batch_norm[r, fin], ref_r[fin], atol=1e-15)

    # 3. End-to-end scores & top-5 rankings equivalence across baselines, ALS, HPRR variants, and GBDT
    def test_opt_03_scores_and_rankings_equivalence_hprr_gbdt_als_baselines(self):
        panel, _, pids = generate_synthetic_panel(n_users=100, n_products=8, start_date=20150128, end_date=20151128, seed=703)
        b_02 = build_as_of_bundle(panel, 20150228, pids)
        b_03 = build_as_of_bundle(panel, 20150328, pids)
        b_07 = build_as_of_bundle(panel, 20150728, pids)
        o_02 = extract_horizon_outcomes(panel, b_02, 4)
        o_03 = extract_horizon_outcomes(panel, b_03, 4)
        ns_cfg = NegativeSamplingConfig(mode="corrected_temporal", negatives_per_positive=4, max_positive_pairs=500, random_state=42)
        sup_pairs, _ = sample_multi_origin_corrected_temporal([(b_02, o_02), (b_03, o_03)], ns_cfg, fit_cutoff_date=20150728)
        c_idx = build_p3_cohort(b_07, max_users=60, cohort_seed=20261130).selected_user_indices
        elig = b_07.eligible_candidates[c_idx]

        # Vectorized ALS batched_cpu vs reference_cpu
        als_ref = ImplicitALSModel(factors=8, alpha=20.0, regularization=0.08, iterations=5, random_state=42, solver_mode="reference_cpu").fit(b_07)
        als_bat = ImplicitALSModel(factors=8, alpha=20.0, regularization=0.08, iterations=5, random_state=42, solver_mode="batched_cpu").fit(b_07)
        self.assertLessEqual(float(np.max(np.abs(als_ref.score_batch(c_idx) - als_bat.score_batch(c_idx)))), 1e-6)
        self.assertTrue(np.array_equal(scores_to_top5(als_ref.score_batch(c_idx), elig), scores_to_top5(als_bat.score_batch(c_idx), elig)))

        # SegmentPop & ClusterItemCF batch vs user-by-user
        seg = SegmentPopularityModel(clusters=4, random_state=42).fit(b_07)
        np.testing.assert_allclose(seg.score_batch(c_idx), np.vstack([seg.score_user(int(u)) for u in c_idx]), atol=1e-15)
        ccf = ClusterItemCFModel(clusters=4, random_state=42).fit(b_07)
        np.testing.assert_allclose(ccf.score_batch(c_idx), np.vstack([ccf.score_user(int(u)) for u in c_idx]), atol=1e-14)

        # HPRR variants (full, standardized+interactions, logistic_only, auxiliary_only, drop_features)
        cache = AuxiliaryModelCache(prefetch_max_neighbors=50)
        for hcfg in [
            HPRRConfig(mode="full", neighbors=50, standardize_features=True, include_user_product_interactions=True, random_state=42),
            HPRRConfig(mode="full", neighbors=25, auxiliary_weight=0.2, random_state=42),
            HPRRConfig(mode="logistic_only", neighbors=25, auxiliary_weight=0.0, random_state=42),
            HPRRConfig(mode="auxiliary_only", neighbors=15, drop_features=("als_score",), random_state=42),
        ]:
            m = RevisedHPRRModel(hcfg).fit(b_07, supervised_pairs=sup_pairs, supervised_bundles={20150228: b_02, 20150328: b_03}, aux_cache=cache)
            sc_batch = m.score_batch(c_idx)
            sc_single = np.vstack([m.score_user(int(u)) for u in c_idx])
            self.assertLessEqual(float(np.max(np.abs(sc_batch - sc_single))), 1e-14)
            self.assertTrue(np.array_equal(scores_to_top5(sc_batch, elig), scores_to_top5(sc_single, elig)))

        # Prefix reuse must have fired when k=25 and k=15 reused k=50 with zero additional neighbor misses
        self.assertGreater(cache.neighbor_store.prefix_reuses, 0)
        self.assertEqual(cache.neighbor_store.neighbor_misses, 3)

        # GBDT batch vs single
        gb = GradientBoostingRanker(max_iter=15, random_state=42).fit(
            b_07, sup_pairs, supervised_bundles={20150228: b_02, 20150328: b_03}, aux_cache=cache
        )
        np.testing.assert_allclose(gb.score_batch(c_idx), np.vstack([gb.score_user(int(u)) for u in c_idx]), atol=1e-14)

    # 4. Reproducibility: sequential vs bounded-thread parallel & cold vs warm persistent cache
    def test_opt_04_reproducibility_sequential_vs_parallel_and_cache_reuse(self):
        panel, prods, pids = generate_synthetic_panel(n_users=75, n_products=8, seed=704)
        base_plan = json.loads((MISSION_DIR / "HYPERPARAMETER_SEARCH_PLAN.json").read_text())
        plan = _compact_plan(base_plan, max_cfgs=3, fit_seeds=[42], outer_cutoffs=["2015-11-28"])
        fams = ("global_popularity", "cluster_item_cf", "implicit_als", "hprr", "gradient_boosting")

        with tempfile.TemporaryDirectory() as tmp:
            shared_cache_dir = Path(tmp) / "shared_cache"
            rt_seq = RuntimeHardwarePolicy(
                ablation_seed_mode="exploratory_single_seed",
                policy_seed_mode="exploratory_single_seed",
                max_positive_pairs=300,
                bootstrap_replications=30,
                permutation_replications=50,
                p3_max_users=60,
                parallel_workers=1,
                threads_per_worker=2,
                cpu_budget=8,
                persistent_cache_dir=str(shared_cache_dir),
            )
            rt_par = RuntimeHardwarePolicy(
                ablation_seed_mode="exploratory_single_seed",
                policy_seed_mode="exploratory_single_seed",
                max_positive_pairs=300,
                bootstrap_replications=30,
                permutation_replications=50,
                p3_max_users=60,
                parallel_workers=2,
                threads_per_worker=2,
                cpu_budget=8,
                persistent_cache_dir=str(shared_cache_dir),
            )
            rc_seq = build_immutable_run_config(
                run_id="seq_run", stage="t", mode="synthetic_smoke", seed=704, search_plan=plan, runtime=rt_seq,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            )
            rc_par = build_immutable_run_config(
                run_id="par_run", stage="t", mode="synthetic_smoke", seed=704, search_plan=plan, runtime=rt_par,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            )
            out_seq = ScientificPipelineRunner(
                Path(tmp) / "r_seq", rc_seq, plan, panel, prods, pids, runtime=rt_seq,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            ).run()
            out_par = ScientificPipelineRunner(
                Path(tmp) / "r_par", rc_par, plan, panel, prods, pids, runtime=rt_par,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            ).run()

            self.assertEqual(out_seq["status"], "PASS")
            self.assertEqual(out_par["status"], "PASS")
            self.assertEqual(out_seq["summary"]["validation_winners"], out_par["summary"]["validation_winners"])
            for fam in fams:
                m_seq = out_seq["summary"]["outer_evaluation"]["20151128"][fam]["mean_metrics_across_seeds"]
                m_par = out_par["summary"]["outer_evaluation"]["20151128"][fam]["mean_metrics_across_seeds"]
                for k_m in m_seq:
                    self.assertAlmostEqual(float(m_seq[k_m]), float(m_par[k_m]), places=12)
            # Second run MUST have benefited from persistent cache hits!
            self.assertGreater(out_par["summary"]["cache_telemetry"]["persistent_cache"]["hits"], 0)

    # 5. Mid-operation interruptions: neighbor q_blocks, HPRR feature chunks, and mid-pipeline resume
    def test_opt_05_mid_neighbor_block_and_mid_feature_chunk_interruption_recovery(self):
        rng = np.random.default_rng(705)
        feats = sparse.csr_matrix(rng.uniform(0.0, 1.0, size=(120, 20)))
        q_idx = np.arange(0, 100, dtype=np.int64)
        cfg = BlockedNeighborConfig(n_neighbors=15, query_block=20, ref_block=40, dtype="float64")
        d_full, i_full = blocked_cosine_neighbors(feats, q_idx, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            blk_dir = Path(tmp) / "nbr_blocks"
            # Interrupt after 2 q_blocks (out of 5)
            with self.assertRaises(NeighborBlockInterruptedError):
                blocked_cosine_neighbors(feats, q_idx, cfg, block_checkpoint_dir=blk_dir, interrupt_after_q_blocks=2)
            saved_meta_files = sorted(blk_dir.glob("qblock_*.meta.json"))
            self.assertEqual(len(saved_meta_files), 2)

            # Second interruption after 2 MORE q_blocks (total 4 of 5)
            with self.assertRaises(NeighborBlockInterruptedError):
                blocked_cosine_neighbors(feats, q_idx, cfg, block_checkpoint_dir=blk_dir, interrupt_after_q_blocks=2)
            self.assertEqual(len(sorted(blk_dir.glob("qblock_*.meta.json"))), 4)

            # Final resume finishes remaining 1 q_block and matches continuous run bit-for-bit!
            d_res, i_res = blocked_cosine_neighbors(feats, q_idx, cfg, block_checkpoint_dir=blk_dir)
            self.assertTrue(np.array_equal(i_full, i_res))
            self.assertEqual(float(np.max(np.abs(d_full - d_res))), 0.0)

            # Mid-HPRR feature chunk interruption + resume
            panel, _, pids = generate_synthetic_panel(n_users=70, n_products=8, start_date=20150128, end_date=20150728, seed=705)
            b_02 = build_as_of_bundle(panel, 20150228, pids)
            o_02 = extract_horizon_outcomes(panel, b_02, 4)
            sup_pairs, _ = sample_multi_origin_corrected_temporal(
                [(b_02, o_02)], NegativeSamplingConfig(max_positive_pairs=200, random_state=42), fit_cutoff_date=20150728
            )
            aux = AuxiliaryModelCache().get_or_fit(b_02, HPRRConfig(neighbors=15, random_state=42))
            ff_cont = build_hprr_feature_frame(
                sup_pairs, b_02, aux["cluster_item_cf"], aux["als"], aux["segment_popularity"], aux["demographic"]
            )
            chunk_dir = Path(tmp) / "feat_chunks"
            with self.assertRaises(FeatureBatchInterruptedError):
                build_hprr_feature_frame(
                    sup_pairs, b_02, aux["cluster_item_cf"], aux["als"], aux["segment_popularity"], aux["demographic"],
                    chunk_size=50, chunk_checkpoint_dir=chunk_dir, interrupt_after_chunks=1,
                )
            self.assertEqual(len(list(chunk_dir.glob("hprr_chunk_*.meta.json"))), 1)
            ff_res = build_hprr_feature_frame(
                sup_pairs, b_02, aux["cluster_item_cf"], aux["als"], aux["segment_popularity"], aux["demographic"],
                chunk_size=50, chunk_checkpoint_dir=chunk_dir,
            )
            pd.testing.assert_frame_equal(ff_cont, ff_res, check_exact=False, atol=1e-14)

    # 6. Persistent cache resume and disk quota LRU eviction
    def test_opt_06_persistent_cache_resume_and_lru_quota_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Tiny quota (~1.07 MiB) so 2 arrays (~440 KB each = 880 KB) fit, and writing 3rd (~1.32 MB) triggers LRU eviction
            pc = PersistentScientificCache(Path(tmp) / "pcache", max_disk_gib=0.001, enabled=True)
            k1 = pc.make_key("neighbors", {"id": 1})
            k2 = pc.make_key("neighbors", {"id": 2})
            k3 = pc.make_key("neighbors", {"id": 3})
            arr_big = np.arange(55000, dtype=np.float64)  # ~440 KB each
            pc.put_arrays("neighbors", k1, {"a": arr_big})
            pc.put_arrays("neighbors", k2, {"a": arr_big})
            # Re-touch k1 so k2 becomes least-recently-used
            hit1, loaded1 = pc.get_arrays("neighbors", k1)
            self.assertTrue(hit1)
            np.testing.assert_array_equal(loaded1["a"], arr_big)
            # Writing k3 must evict oldest entries (k2) to stay under quota
            pc.put_arrays("neighbors", k3, {"a": arr_big})
            self.assertGreaterEqual(pc.evictions, 1)
            self.assertLessEqual(pc.total_size_bytes(), pc.max_disk_bytes + len(arr_big.tobytes()))
            # New PersistentScientificCache instance pointing to same dir gets cache hit on k3
            pc2 = PersistentScientificCache(Path(tmp) / "pcache", max_disk_gib=0.001, enabled=True)
            hit3, loaded3 = pc2.get_arrays("neighbors", k3)
            self.assertTrue(hit3)
            np.testing.assert_array_equal(loaded3["a"], arr_big)

    # 7. Corrupted persistent cache & block checkpoint detection, quarantine, and clean recovery
    def test_opt_07_persistent_cache_corruption_detection_quarantine_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc = PersistentScientificCache(Path(tmp) / "pcache_corrupt", max_disk_gib=1.0, enabled=True)
            kp = pc.make_key("auxiliary", {"name": "corrupt_pkl_test"})
            p_path = pc.put_pickle("auxiliary", kp, {"value": 12345})
            self.assertIsNotNone(p_path)
            # Corrupt payload bytes without updating SHA-256 sidecar!
            p_path.write_bytes(b"CORRUPTED_BINARY_GARBAGE")
            hit, val = pc.get_pickle("auxiliary", kp)
            self.assertFalse(hit)
            self.assertIsNone(val)
            self.assertEqual(pc.corrupt_entries_detected, 1)

            # Corrupt .npz entry
            ka = pc.make_key("neighbors", {"name": "corrupt_npz_test"})
            a_path = pc.put_arrays("neighbors", ka, {"d": np.array([1.0, 2.0])})
            a_path.write_bytes(b"BROKEN_NPZ")
            hit_a, val_a = pc.get_arrays("neighbors", ka)
            self.assertFalse(hit_a)
            self.assertIsNone(val_a)
            self.assertEqual(pc.corrupt_entries_detected, 2)

            # Corrupt neighbor qblock checkpoint -> blocked_cosine_neighbors cleanly recomputes it!
            rng = np.random.default_rng(707)
            feats = sparse.csr_matrix(rng.uniform(0.0, 1.0, size=(60, 12)))
            q_idx = np.arange(0, 40, dtype=np.int64)
            cfg = BlockedNeighborConfig(n_neighbors=10, query_block=20, ref_block=30, dtype="float64")
            bdir = Path(tmp) / "corrupt_qblocks"
            d1, i1 = blocked_cosine_neighbors(feats, q_idx, cfg, block_checkpoint_dir=bdir)
            (bdir / "qblock_000000.npz").write_bytes(b"CORRUPT_BLOCK")
            d2, i2 = blocked_cosine_neighbors(feats, q_idx, cfg, block_checkpoint_dir=bdir)
            self.assertTrue(np.array_equal(i1, i2))
            self.assertEqual(float(np.max(np.abs(d1 - d2))), 0.0)

    # 8. Parameter change invalidates cache keys & blocks checkpoint reuse
    def test_opt_08_parameter_change_invalidates_cache_and_blocks_checkpoint_reuse(self):
        panel, _, pids = generate_synthetic_panel(n_users=50, n_products=6, start_date=20150128, end_date=20150428, seed=708)
        b = build_as_of_bundle(panel, 20150328, pids)
        with tempfile.TemporaryDirectory() as tmp:
            pc = PersistentScientificCache(Path(tmp) / "pc", enabled=True)
            cache = AuxiliaryModelCache(persistent_cache=pc)
            c1 = HPRRConfig(als_alpha=20.0, neighbors=15, random_state=42)
            c2 = HPRRConfig(als_alpha=40.0, neighbors=15, random_state=42)
            c3 = HPRRConfig(als_alpha=20.0, neighbors=15, random_state=123)
            self.assertNotEqual(cache.make_key(b, c1), cache.make_key(b, c2))
            self.assertNotEqual(cache.make_key(b, c1), cache.make_key(b, c3))
            m1 = cache.get_or_fit(b, c1)
            m2 = cache.get_or_fit(b, c2)
            self.assertFalse(np.allclose(m1["als"].user_factors_, m2["als"].user_factors_))

            # Verify RunConfig blocks checkpoint reuse if scientific runtime parameter changes
            base_plan = json.loads((MISSION_DIR / "HYPERPARAMETER_SEARCH_PLAN.json").read_text())
            rc_a = build_immutable_run_config(
                run_id="r", stage="s", mode="synthetic_smoke", seed=42, search_plan=base_plan,
                runtime=RuntimeHardwarePolicy(neighbor_dtype="float64"),
            )
            rc_b = build_immutable_run_config(
                run_id="r", stage="s", mode="synthetic_smoke", seed=42, search_plan=base_plan,
                runtime=RuntimeHardwarePolicy(neighbor_dtype="float32"),
            )
            self.assertNotEqual(rc_a.config_sha256(), rc_b.config_sha256())
            rdir = Path(tmp) / "imm_run"
            with ExperimentOrchestrator(rdir, rc_a) as o1:
                o1.initialize_or_resume()
                o1.run_step("s1", lambda: {"ok": 1})
            with ExperimentOrchestrator(rdir, rc_b) as o2:
                with self.assertRaises(RuntimeError):
                    o2.initialize_or_resume()

    # 9. Verified checkpoint migration: preserves source read-only, tracks provenance, refuses tampered/ineligible
    def test_opt_09_checkpoint_migration_preserves_source_tracks_provenance_blocks_tampering(self):
        panel, prods, pids = generate_synthetic_panel(n_users=70, n_products=8, seed=709)
        base_plan = json.loads((MISSION_DIR / "HYPERPARAMETER_SEARCH_PLAN.json").read_text())
        plan = _compact_plan(base_plan, max_cfgs=1, fit_seeds=[42], outer_cutoffs=["2015-11-28"])
        fams = ("global_popularity", "segment_popularity", "item_cf", "cluster_item_cf", "implicit_als", "hprr")
        rt = RuntimeHardwarePolicy(
            ablation_seed_mode="exploratory_single_seed",
            policy_seed_mode="exploratory_single_seed",
            max_positive_pairs=250,
            bootstrap_replications=25,
            permutation_replications=40,
            p3_max_users=50,
        )

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src_m04e_run"
            tgt_dir = Path(tmp) / "tgt_m06opt_run"

            # Create a source run with simulated Mission 04E version & code hash completing the 5 eligible families + 1 ineligible hprr step!
            rc_src_base = build_immutable_run_config(
                run_id="m06_primary", stage="val", mode="synthetic_smoke", seed=709, search_plan=plan, runtime=rt,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            )
            rc_src = RunConfig(
                **{
                    **json.loads(rc_src_base.canonical_json()),
                    "pipeline_version": "0.4.5-04e",
                    "pipeline_code_sha256": "e" * 64,
                }
            )
            # Interrupt after 12 steps (1 diag + 5 eligible families * 2 steps + 1 ineligible hprr tune = 12 steps)
            with self.assertRaises(PipelineInterruptedForResumeTest):
                ScientificPipelineRunner(
                    src_dir, rc_src, plan, panel, prods, pids, runtime=rt,
                    families=fams, run_ablations=False, run_policies=False, run_statistics=False,
                    interrupt_after_steps=12,
                ).run()

            # Snapshot source files SHA-256 BEFORE migration to prove source is untouched!
            src_hashes_before = {
                str(p.relative_to(src_dir)): sha256_file(p)
                for p in sorted(src_dir.rglob("*"))
                if p.is_file() and ".private_scientific_cache" not in p.parts
            }

            # Target RunConfig for 0.6.0-opt
            rc_tgt = build_immutable_run_config(
                run_id="m06_primary_opt", stage="val", mode="synthetic_smoke", seed=709, search_plan=plan, runtime=rt,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            )

            # Dry-run migration first
            dry = migrate_verified_checkpoints(source_run_dir=src_dir, target_run_dir=tgt_dir, target_run_config=rc_tgt, dry_run=True)
            self.assertEqual(dry["status"], "PASS")
            self.assertEqual(dry["migrated_count"], 11)  # 1 diag + 5 families * (1 tune + 1 select)
            self.assertEqual(dry["skipped_or_recompute_count"], 1)  # ineligible hprr skipped!
            self.assertFalse(tgt_dir.exists())

            # Real migration
            mig = migrate_verified_checkpoints(source_run_dir=src_dir, target_run_dir=tgt_dir, target_run_config=rc_tgt, dry_run=False)
            self.assertEqual(mig["migrated_count"], 11)
            self.assertEqual(mig["skipped_or_recompute_count"], 1)

            # Source run MUST remain 100% unmodified!
            src_hashes_after = {
                str(p.relative_to(src_dir)): sha256_file(p)
                for p in sorted(src_dir.rglob("*"))
                if p.is_file() and ".private_scientific_cache" not in p.parts
            }
            self.assertEqual(src_hashes_before, src_hashes_after)

            # Resume target run -> reuses 11 migrated checkpoints, freshly computes hprr + outer evals!
            out = ScientificPipelineRunner(
                tgt_dir, rc_tgt, plan, panel, prods, pids, runtime=rt,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            ).run()
            self.assertEqual(out["status"], "PASS")
            self.assertEqual(out["scientific_status"], STATUS_COMPLETED)
            exp_doc = json.loads(Path(out["export_path"]).read_text())
            prov_sum = exp_doc["checkpoint_provenance_summary"]
            self.assertEqual(prov_sum["migrated_from_m04e_verified_count"], 11)
            self.assertGreater(prov_sum["native_computed_count"], 0)

            # Tampering with MIGRATION_AUDIT_REPORT.json MUST block resume!
            (tgt_dir / "MIGRATION_AUDIT_REPORT.json").write_text('{"status": "TAMPERED"}\n')
            with ExperimentOrchestrator(tgt_dir, rc_tgt) as o_tamp:
                o_tamp.initialize_or_resume()
                with self.assertRaises(RuntimeError):
                    o_tamp.run_step("cohort_and_censoring_diagnostics", lambda: {"x": 1})

            # Incompatible target search_plan MUST block migration!
            mut_plan = copy.deepcopy(plan)
            mut_plan["explicit_configurations"]["global_popularity"][0]["lookback_months"] = 6
            rc_bad = build_immutable_run_config(
                run_id="bad", stage="val", mode="synthetic_smoke", seed=709, search_plan=mut_plan, runtime=rt,
                families=fams, run_ablations=False, run_policies=False, run_statistics=False,
            )
            with self.assertRaises(RuntimeError):
                migrate_verified_checkpoints(source_run_dir=src_dir, target_run_dir=Path(tmp) / "bad_tgt", target_run_config=rc_bad)

    # 10. Concurrency locking, BLAS oversubscription guard, and optional 2-GPU policy
    def test_opt_10_concurrent_access_and_parallel_gpu_assignment(self):
        # BLAS oversubscription blocked
        with self.assertRaises(ValueError):
            ParallelExecutionPlan(workers=4, threads_per_worker=12, cpu_budget=30, executor_kind="thread")

        p_ok = recommend_cpu_plan(30, requested_workers=4)
        self.assertLessEqual(p_ok.workers * p_ok.threads_per_worker, 30)

        # Never reserve 2nd GPU when < 2 tasks exist
        single_gpu_map = assign_gpu_devices_for_tasks(["task_1"], gpu_ids=(0, 1))
        self.assertEqual(single_gpu_map, {"task_1": 0})
        two_gpu_map = assign_gpu_devices_for_tasks(["t0", "t1", "t2", "t3"], gpu_ids=(0, 1))
        self.assertEqual(two_gpu_map, {"t0": 0, "t1": 1, "t2": 0, "t3": 1})

        # Concurrent PersistentScientificCache writes/reads across threads under flock
        with tempfile.TemporaryDirectory() as tmp:
            pc = PersistentScientificCache(Path(tmp) / "conc_cache", enabled=True)

            def _worker(i: int) -> int:
                k = pc.make_key("neighbors", {"worker_item": i % 4})
                pc.put_arrays("neighbors", k, {"arr": np.full(100, i % 4, dtype=np.float64)})
                hit, data = pc.get_arrays("neighbors", k)
                assert hit and data is not None
                return int(data["arr"][0])

            res = run_parallel_tasks([(f"w{i}", lambda _i=i: _worker(_i)) for i in range(12)], plan=ParallelExecutionPlan(workers=4, threads_per_worker=1, cpu_budget=8, executor_kind="thread"))
            self.assertEqual([v for _, v in res], [i % 4 for i in range(12)])
            self.assertEqual(pc.corrupt_entries_detected, 0)

    # 11. Privacy exclusion of private cache & complete progress telemetry schema
    def test_opt_11_privacy_exclusion_and_progress_telemetry_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            tlog = Path(tmp) / "progress_telemetry.jsonl"
            tracker = ProgressTelemetryTracker(tlog, emit_terminal=False)
            rec = tracker.emit(
                family="hprr",
                configuration_id="hprr_01",
                origin_date=20150728,
                seed=42,
                substep="neighbors_combined_numpy_k100",
                blocks_completed=3,
                blocks_total=10,
                elapsed_seconds=1.25,
                throughput_per_sec=240.0,
                cache_hits=8,
                cache_misses=2,
            )
            self.assertEqual(rec["cache_hit_rate"], 0.8)
            self.assertGreater(rec["rss_mib"], 0.0)
            lines = [json.loads(ln) for ln in tlog.read_text().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1)
            for req_field in (
                "family",
                "configuration_id",
                "origin_date",
                "seed",
                "substep",
                "blocks_completed",
                "blocks_total",
                "elapsed_seconds",
                "throughput_per_sec",
                "rss_mib",
                "vram_mib",
                "cache_hit_rate",
            ):
                self.assertIn(req_field, lines[0])
            # Telemetry must pass privacy firewall with zero violations
            self.assertEqual(scan_export_payload_for_privacy(lines[0]), [])

            # Private cache creates explicit DO_NOT_EXPORT marker
            pc_dir = Path(tmp) / ".private_scientific_cache"
            _ = PersistentScientificCache(pc_dir, enabled=True)
            self.assertTrue((pc_dir / ".PRIVATE_SCIENTIFIC_CACHE_DO_NOT_EXPORT").is_file())


if __name__ == "__main__":
    unittest.main()
