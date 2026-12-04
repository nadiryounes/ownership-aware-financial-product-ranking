"""12 mandatory adversarial tests (ADV-01..ADV-12) including interruption/resume equivalence and privacy blocking."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

MISSION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MISSION_DIR / "src"))

from digital_4739767_m4.cohorts import build_p3_cohort, describe_p3_followup_slices
from digital_4739767_m4.constants import (
    NotTrainableError,
    PrivacyViolationError,
    TemporalLeakageError,
)
from digital_4739767_m4.evaluation import evaluate_vectorized
from digital_4739767_m4.models import (
    GradientBoostingRanker,
    HPRRConfig,
    RevisedHPRRModel,
    SequentialGRURanker,
    _NumpyMaskedGRU,
    build_calendar_multihot_sequences,
)
from digital_4739767_m4.negative_sampling import NegativeSamplingConfig, sample_corrected_temporal
from digital_4739767_m4.neighbors_blocked import BlockedNeighborConfig, blocked_cosine_neighbors
from digital_4739767_m4.orchestrator import ExperimentOrchestrator, RunConfig, scan_export_payload_for_privacy
from digital_4739767_m4.pipeline_runner import (
    PipelineInterruptedForResumeTest,
    RuntimeHardwarePolicy,
    ScientificPipelineRunner,
    generate_synthetic_panel,
)
from digital_4739767_m4.policies import apply_mc_nba_policy, apply_mmr_policy
from digital_4739767_m4.temporal_panel import build_as_of_bundle, extract_horizon_outcomes


class TestAdversarial12Mandatory(unittest.TestCase):
    def test_adv_01_immature_labels_rejected(self):
        panel, _, pids = generate_synthetic_panel(n_users=50, n_products=6, start_date=20150128, end_date=20150728, seed=101)
        b_mar = build_as_of_bundle(panel, 20150328, pids)
        o_mar = extract_horizon_outcomes(panel, b_mar, horizon_months=3)  # ends 20150628
        b_may = build_as_of_bundle(panel, 20150528, pids)                 # cutoff 20150528 < 20150628
        pairs, _ = sample_corrected_temporal(b_mar, o_mar, NegativeSamplingConfig(random_state=42))
        with self.assertRaises(TemporalLeakageError):
            RevisedHPRRModel(HPRRConfig()).fit(b_may, pairs, supervised_bundle=b_mar)
        with self.assertRaises(TemporalLeakageError):
            GradientBoostingRanker(max_iter=10).fit(b_may, pairs, supervised_bundle=b_mar)
        with self.assertRaises(TemporalLeakageError):
            SequentialGRURanker(max_epochs=2, min_history_months=1, backend="numpy_reference").fit(b_may, [(b_mar, o_mar)])

    def test_adv_02_empty_and_single_class_supervised_raise_not_trainable(self):
        panel, _, pids = generate_synthetic_panel(n_users=30, n_products=6, start_date=20150128, end_date=20150428, seed=102)
        b = build_as_of_bundle(panel, 20150328, pids)
        empty_df = pd.DataFrame(columns=["row_id", "user_idx", "item_idx", "origin_date", "horizon_end_date", "label"])
        with self.assertRaises(NotTrainableError):
            RevisedHPRRModel(HPRRConfig(mode="full")).fit(b, empty_df, supervised_bundle=b)
        with self.assertRaises(NotTrainableError):
            RevisedHPRRModel(HPRRConfig(mode="logistic_only")).fit(b, None)
        with self.assertRaises(NotTrainableError):
            GradientBoostingRanker().fit(b, empty_df, supervised_bundle=b)

    def test_adv_03_absent_at_origin_reappearing_in_horizon(self):
        prods = ("p0", "p1", "p2")
        df = pd.DataFrame(
            [
                {"customer_id": "ABSENT_AT_ORIG", "date_int": 20150128, "age": 40, "seniority_months": 10, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 0, "p1": 0, "p2": 0},
                {"customer_id": "ABSENT_AT_ORIG", "date_int": 20150328, "age": 40, "seniority_months": 12, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 1, "p1": 0, "p2": 0},
                {"customer_id": "PRESENT", "date_int": 20150128, "age": 35, "seniority_months": 10, "gender": "V", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "B", "p0": 0, "p1": 0, "p2": 0},
                {"customer_id": "PRESENT", "date_int": 20150228, "age": 35, "seniority_months": 11, "gender": "V", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "B", "p0": 0, "p1": 0, "p2": 0},
                {"customer_id": "PRESENT", "date_int": 20150328, "age": 35, "seniority_months": 12, "gender": "V", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "B", "p0": 0, "p1": 1, "p2": 0},
            ]
        )
        b = build_as_of_bundle(df, 20150228, prods)
        coh = build_p3_cohort(b, max_users=100)
        self.assertNotIn("ABSENT_AT_ORIG", coh.selected_customer_ids)
        o = extract_horizon_outcomes(df, b, horizon_months=1)
        pairs, _ = sample_corrected_temporal(b, o, NegativeSamplingConfig(require_exact_origin_snapshot=True))
        self.assertNotIn("ABSENT_AT_ORIG", set(pairs["customer_id"].tolist()))

    def test_adv_04_dropout_with_and_without_prior_acquisition(self):
        prods = ("p0", "p1", "p2")
        df = pd.DataFrame(
            [
                # Drops out after acquiring p0 in Feb
                {"customer_id": "DROP_ACQ", "date_int": 20150128, "age": 30, "seniority_months": 5, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 0, "p1": 0, "p2": 0},
                {"customer_id": "DROP_ACQ", "date_int": 20150228, "age": 30, "seniority_months": 6, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 1, "p1": 0, "p2": 0},
                # Drops out with zero acquisitions
                {"customer_id": "DROP_NO", "date_int": 20150128, "age": 31, "seniority_months": 5, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 0, "p1": 0, "p2": 0},
                {"customer_id": "DROP_NO", "date_int": 20150228, "age": 31, "seniority_months": 6, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 0, "p1": 0, "p2": 0},
            ]
        )
        b = build_as_of_bundle(df, 20150128, prods)
        o = extract_horizon_outcomes(df, b, horizon_months=2)
        coh = build_p3_cohort(b, max_users=100)
        sl = describe_p3_followup_slices(coh, b, o)
        p4 = sl["partition_4way"]
        self.assertEqual(p4["censored_with_observed_acquisition"], 1)
        self.assertEqual(p4["censored_without_observed_acquisition"], 1)
        self.assertEqual(p4["partition_sum"], 2)

    def test_adv_05_sequence_zero_acq_and_missing_observation_months(self):
        prods = ("p0", "p1", "p2")
        df = pd.DataFrame(
            [
                # Present Jan, Feb (acq p0), ABSENT Mar, Present Apr (zero acq), Present May (zero acq)
                {"customer_id": "GAP_U", "date_int": 20150128, "age": 40, "seniority_months": 10, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 0, "p1": 0, "p2": 0},
                {"customer_id": "GAP_U", "date_int": 20150228, "age": 40, "seniority_months": 11, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 1, "p1": 0, "p2": 0},
                {"customer_id": "GAP_U", "date_int": 20150428, "age": 40, "seniority_months": 13, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 1, "p1": 0, "p2": 0},
                {"customer_id": "GAP_U", "date_int": 20150528, "age": 40, "seniority_months": 14, "gender": "H", "country": "ES", "family_status": "1", "activity": "N", "sub_market": "A", "p0": 1, "p1": 0, "p2": 0},
            ]
        )
        b = build_as_of_bundle(df, 20150528, prods)
        seqs, mask, _, _ = build_calendar_multihot_sequences(b, np.array([0]), max_history_months=5, min_history_months=2)
        # Observed channel is [1, 1, 0 (Mar absent!), 1 (Apr observed 0-acq), 1 (May observed 0-acq)]
        np.testing.assert_array_equal(seqs[0, :, 3], np.array([1.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float32))
        net = _NumpyMaskedGRU(4, 5, 6, 3, seed=7)
        l1, _, _ = net.forward(seqs, mask)
        self.assertTrue(np.isfinite(l1).all())

    def test_adv_06_malformed_and_ineligible_recommendation_indices_rejected(self):
        truth = np.array([[0, 1, 0, 0, 0, 0]], dtype=bool)
        cats = np.arange(6, dtype=np.int64)
        elig = np.array([[False, True, True, True, True, True]], dtype=bool)
        for bad in [
            np.array([[1.2, 2.0, 3.0, 4.0, 5.0]], dtype=np.float64),
            np.array([[np.nan, 2.0, 3.0, 4.0, 5.0]], dtype=np.float64),
            np.array([[1, 2, 3, 4, 99]], dtype=np.int64),
            np.array([[1, 2, 2, 4, 5]], dtype=np.int64),
            np.array([[1, -1, 3, -1, -1]], dtype=np.int64),
            np.array([[0, 1, 2, 3, 4]], dtype=np.int64),
        ]:
            with self.assertRaises(ValueError):
                evaluate_vectorized(bad, truth, cats, eligible_candidates=elig)

    def test_adv_07_identical_and_zero_vectors_exact_k_neighbors(self):
        x = np.vstack([np.ones((15, 6)), np.zeros((15, 6))])
        qs = np.array([0, 7, 14, 15, 22, 29], dtype=np.int64)
        _, idx = blocked_cosine_neighbors(x, qs, BlockedNeighborConfig(n_neighbors=5, exclude_self_before_topk=True))
        self.assertEqual(idx.shape, (6, 5))
        for r, q_u in enumerate(qs):
            self.assertNotIn(int(q_u), idx[r].tolist())
            self.assertEqual(len(set(idx[r].tolist())), 5)

    def test_adv_08_permuted_products_csv_invariance(self):
        pids = ("a", "b", "c", "d", "e", "f")
        prods = pd.DataFrame(
            [
                {"product_id": pid, "category": f"cat_{j % 3}", "expected_margin": 10.0 * (j + 1), "contact_cost": 1.0, "min_age": 18, "max_age": 70}
                for j, pid in enumerate(pids)
            ]
        )
        rng = np.random.default_rng(108)
        prods_perm = prods.sample(frac=1.0, random_state=99).reset_index(drop=True)
        scores = rng.random((10, 6))
        elig = rng.random((10, 6)) > 0.2
        profs = pd.DataFrame({"age": rng.integers(16, 80, size=10).astype(float)})

        mc1 = apply_mc_nba_policy(scores, elig, prods, value_weight=0.2, apply_age_rules=True, profiles_df=profs, product_ids=pids)
        mc2 = apply_mc_nba_policy(scores, elig, prods_perm, value_weight=0.2, apply_age_rules=True, profiles_df=profs, product_ids=pids)
        np.testing.assert_array_equal(mc1.recommendations, mc2.recommendations)

        mmr1 = apply_mmr_policy(scores, elig, prods, mmr_lambda=0.5, apply_age_rules=True, profiles_df=profs, product_ids=pids)
        mmr2 = apply_mmr_policy(scores, elig, prods_perm, mmr_lambda=0.5, apply_age_rules=True, profiles_df=profs, product_ids=pids)
        np.testing.assert_array_equal(mmr1.recommendations, mmr2.recommendations)

    def test_adv_09_age_rules_parity_between_mc_nba_and_mmr(self):
        pids = ("p0", "p1", "p2", "p3", "p4", "p5")
        prods = pd.DataFrame(
            [
                {"product_id": pid, "category": f"c{j % 3}", "expected_margin": 50.0, "contact_cost": 5.0, "min_age": 25 if j < 3 else 18, "max_age": 65 if j >= 3 else 99}
                for j, pid in enumerate(pids)
            ]
        )
        scores = np.tile(np.linspace(0.9, 0.1, 6), (4, 1))
        elig = np.ones((4, 6), dtype=bool)
        profs = pd.DataFrame({"age": [16.0, 22.0, 40.0, 72.0]})
        mc = apply_mc_nba_policy(scores, elig, prods, value_weight=0.2, apply_age_rules=True, profiles_df=profs, product_ids=pids)
        mmr = apply_mmr_policy(scores, elig, prods, mmr_lambda=0.5, apply_age_rules=True, profiles_df=profs, product_ids=pids)
        np.testing.assert_array_equal(mc.eligible_candidate_counts, mmr.eligible_candidate_counts)
        self.assertEqual(mc.empty_list_count, mmr.empty_list_count)
        self.assertEqual(mc.short_list_count, mmr.short_list_count)

    def test_adv_10_unauthorized_scientific_training_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Locked without unlock flag
            p1 = subprocess.run(
                [sys.executable, "-B", str(MISSION_DIR / "scripts/run_experiment.py"), "--mode", "scientific-training", "--run-dir", str(Path(tmp) / "r1")],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p1.returncode, 0)

            # 2. Still locked if Mission 05 receipt reports FAIL for cuda_equivalence
            bad_receipt = Path(tmp) / "bad_receipt.json"
            bad_receipt.write_text(json.dumps({"status": "PASS", "cuda_equivalence": "FAIL"}))
            p2 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(MISSION_DIR / "scripts/run_experiment.py"),
                    "--mode",
                    "scientific-training",
                    "--unlock-scientific-training",
                    "--mission05-receipt",
                    str(bad_receipt),
                    "--run-dir",
                    str(Path(tmp) / "r2"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p2.returncode, 0)

    def test_adv_11_interruption_and_resume_bit_exact_equivalence(self):
        panel, prods, pids = generate_synthetic_panel(n_users=110, n_products=8, seed=777)
        base_plan = json.loads((MISSION_DIR / "HYPERPARAMETER_SEARCH_PLAN.json").read_text())
        plan = copy.deepcopy(base_plan)
        for fam, cfgs in plan["explicit_configurations"].items():
            plan["explicit_configurations"][fam] = cfgs[:1]
            if fam == "sequential_gru":
                plan["explicit_configurations"][fam][0]["max_epochs"] = 2
                plan["explicit_configurations"][fam][0]["batch_size"] = 32
            elif fam == "gradient_boosting":
                plan["explicit_configurations"][fam][0]["max_iter"] = 10
        plan["fit_seeds"] = [42, 123]
        plan["outer_cutoffs"] = ["2015-11-28", "2015-12-28"]

        runtime = RuntimeHardwarePolicy(
            max_positive_pairs=800,
            bootstrap_replications=50,
            permutation_replications=100,
            p3_max_users=100,
            enforce_scalar_oracle_check=True,
        )
        fams = ("global_popularity", "implicit_als", "hprr", "gradient_boosting", "sequential_gru")

        with tempfile.TemporaryDirectory() as tmp:
            dir_full = Path(tmp) / "full"
            dir_res = Path(tmp) / "interrupted_resumed"
            rc = RunConfig(run_id="resume_equiv", stage="adv11", mode="synthetic_smoke", seed=777, max_memory_mib=8192)

            # 1. Uninterrupted baseline run
            out_full = ScientificPipelineRunner(
                dir_full, rc, plan, panel, prods, pids, runtime=runtime, families=fams, run_ablations=False
            ).run()

            # 2. Interrupted mid-run after 10 steps, then resumed cleanly
            runner_part1 = ScientificPipelineRunner(
                dir_res, rc, plan, panel, prods, pids, runtime=runtime, families=fams, run_ablations=False, interrupt_after_steps=10
            )
            with self.assertRaises(PipelineInterruptedForResumeTest):
                runner_part1.run()

            state_mid = json.loads((dir_res / "checkpoint_state.json").read_text())
            self.assertEqual(len(state_mid["completed_steps"]), 10)
            self.assertEqual(state_mid["status"], "RUNNING")

            out_res = ScientificPipelineRunner(
                dir_res, rc, plan, panel, prods, pids, runtime=runtime, families=fams, run_ablations=False
            ).run()
            state_end = json.loads((dir_res / "checkpoint_state.json").read_text())
            self.assertEqual(state_end["resume_count"], 1)
            self.assertEqual(state_end["status"], "PASS")

            # Strip non-deterministic wall-time fields and verify EXACT equivalence of all scientific outputs!
            def _strip_timing(obj):
                if isinstance(obj, dict):
                    return {k: _strip_timing(v) for k, v in obj.items() if k not in ("fit_seconds", "auxiliary_cache_stats", "cache_telemetry")}
                if isinstance(obj, list):
                    return [_strip_timing(x) for x in obj]
                return obj

            self.assertEqual(_strip_timing(out_full["summary"]), _strip_timing(out_res["summary"]))

    def test_adv_12_privacy_firewall_and_concurrency_lock(self):
        # Recursive privacy scanner catches forbidden keys at any nesting depth and secret patterns
        for payload in [
            {"nested": {"ncodpers": "99999"}},
            {"rows": [{"customer_id": "SYN_001"}]},
            {"diagnostics": {"per_user_lists": [[0, 1, 2]]}},
            {"note": "-----BEGIN " + "RSA PRIVATE KEY-----\nabc"},
        ]:
            v = scan_export_payload_for_privacy(payload)
            self.assertGreater(len(v), 0)

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "priv"
            rc = RunConfig(run_id="priv_test", stage="adv12", mode="synthetic_smoke", max_memory_mib=8192)
            with ExperimentOrchestrator(rdir, rc) as orch:
                orch.initialize_or_resume()
                with self.assertRaises(PrivacyViolationError):
                    orch.run_step("bad_ckpt", lambda: {"customer_id": "LEAK_1"})
                with self.assertRaises(PrivacyViolationError):
                    orch.finalize_aggregate_export({"users": [{"ncodpers": 12345}]})
                # Confirm aggregate_outputs.json was NEVER created on blocked export!
                self.assertFalse((rdir / "aggregate_outputs.json").exists())


if __name__ == "__main__":
    unittest.main()
