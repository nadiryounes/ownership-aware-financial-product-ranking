"""Comprehensive synthetic tests for Mission 07-C LOT A (A01-A09) and frozen 06-OPT-B compatibility."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from digital_4739767_m4.orchestrator import compute_pipeline_code_sha256, sha256_file
from digital_4739767_m4.pipeline_runner import (
    ALL_MODEL_FAMILIES,
    RuntimeHardwarePolicy,
    ScientificPipelineRunner,
    build_immutable_run_config,
    generate_synthetic_panel,
)
from digital_4739767_m4.policies import apply_mc_nba_policy, extract_pareto_frontier
from digital_4739767_m7c.a01_integrity import run_a01_integrity_audit
from digital_4739767_m7c.a02_validation_audit import independent_select_winner, run_a02_validation_audit
from digital_4739767_m7c.a03_statistical_repro import (
    _aggregate_customer_seeds,
    independent_holm_adjust,
    run_a03_statistical_reproduction,
)
from digital_4739767_m7c.a04_top7_metrics import (
    evaluate_independent_scalar_at_k,
    evaluate_vectorized_at_k,
    run_a04_top7_evaluation,
    scores_to_topk,
)
from digital_4739767_m7c.a05_candidate_ceilings import (
    compute_candidate_distribution_stats,
    compute_theoretical_precision_ceilings,
    run_a05_candidate_and_ceiling_analysis,
)
from digital_4739767_m7c.a06_history_stratification import (
    assign_history_stratum,
    compute_prior_acquisition_counts,
    run_a06_history_stratification,
)
from digital_4739767_m7c.a07_popularity_drift import run_a07_popularity_drift
from digital_4739767_m7c.a08_mcnba_factorial import run_a08_mcnba_factorial
from digital_4739767_m7c.a09_hprr_blend_audit import run_a09_hprr_blend_audit
from digital_4739767_m7c.common import AlignmentVerificationError, EXPECTED_M06_CODE_SHA256, PrimaryRunContext


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


@pytest.fixture(scope="module")
def synthetic_primary_env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Create a complete synthetic Mission 06-OPT-B run (checkpoints + working_arrays + persistent cache)."""
    base = tmp_path_factory.mktemp("m07c_synth_primary")
    run_dir = base / "primary_run_opt_b"
    cache_dir = base / "private_scientific_cache_opt_b"

    panel_df, products_df, product_ids = generate_synthetic_panel(n_users=140, n_products=12, seed=20261130)
    full_plan = json.loads((ROOT / "HYPERPARAMETER_SEARCH_PLAN.json").read_text(encoding="utf-8"))
    plan = copy.deepcopy(full_plan)

    # Compact synthetic search plan ensuring HPRR has an auxiliary_weight=0.0 config that wins cleanly
    for fam, cfgs in plan["explicit_configurations"].items():
        if fam == "hprr":
            # Include hprr_24 (auxiliary_weight=0.0) as the sole HPRR config or alongside a 0.2 config
            c0 = next(c for c in cfgs if c["configuration_id"] == "hprr_24")
            c1 = next(c for c in cfgs if c["configuration_id"] == "hprr_04")
            plan["explicit_configurations"][fam] = [c0, c1]
        elif fam == "sequential_gru":
            sub = cfgs[:2]
            for c in sub:
                c["max_epochs"] = 2
                c["batch_size"] = 32
            plan["explicit_configurations"][fam] = sub
        elif fam == "gradient_boosting":
            sub = cfgs[:2]
            for c in sub:
                c["max_iter"] = 15
            plan["explicit_configurations"][fam] = sub
        else:
            plan["explicit_configurations"][fam] = cfgs[:2]

    plan["fit_seeds"] = [42, 123]
    plan["outer_cutoffs"] = ["2015-11-28", "2016-01-28"]
    plan["hprr_ablations"] = ["full", "logistic_only", "auxiliary_only", "drop_als"]

    runtime = RuntimeHardwarePolicy(
        als_solver_mode="batched_cpu",
        neighbor_backend="blocked_revised_cpu",
        neighbor_dtype="float64",
        gbdt_backend="hist_gbdt",
        gru_backend="numpy_reference",
        gru_device="cpu",
        gru_min_history_months=2,
        ablation_seed_mode="primary_3_seeds",
        policy_seed_mode="primary_3_seeds",
        max_positive_pairs=40,
        bootstrap_replications=80,
        permutation_replications=120,
        p3_max_users=110,
        enforce_scalar_oracle_check=True,
        tie_break_policy="deterministic_proposed_v2",
        enable_persistent_cache=True,
        persistent_cache_dir=str(cache_dir),
        persistent_cache_max_disk_gib=2.0,
        parallel_workers=1,
        threads_per_worker=2,
    )
    rc = build_immutable_run_config(
        run_id="synth_m06_primary_opt_b",
        stage="synthetic_m07c_fixture",
        mode="synthetic_smoke",
        seed=20261130,
        search_plan=plan,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_statistics=True,
        run_negative_sampling_comparisons=False,
    )
    runner = ScientificPipelineRunner(
        run_dir=run_dir,
        run_config=rc,
        search_plan=plan,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_statistics=True,
        run_negative_sampling_comparisons=False,
    )
    out = runner.run()
    assert out["status"] == "PASS"
    assert out["scientific_status"] == "COMPLETED"

    return {
        "base": base,
        "run_dir": run_dir,
        "cache_dir": cache_dir,
        "panel_df": panel_df,
        "products_df": products_df,
        "product_ids": product_ids,
        "search_plan": plan,
        "primary_run_snapshot": _snapshot_tree_hashes(run_dir),
        "primary_cache_snapshot": _snapshot_tree_hashes(cache_dir),
    }


def _make_ctx(env: dict, run_dir: Path | None = None, cache_dir: Path | None = None) -> PrimaryRunContext:
    return PrimaryRunContext(
        primary_run_dir=run_dir or env["run_dir"],
        panel_df=env["panel_df"],
        products_df=env["products_df"],
        product_ids=env["product_ids"],
        primary_cache_dir=cache_dir if cache_dir is not None else env["cache_dir"],
        search_plan=env["search_plan"],
    )


def test_frozen_m06_pipeline_code_sha256_preserved() -> None:
    """Mission 07-C must preserve the exact ENSET 0.6.1-opt-b code digest for cache compatibility."""
    assert compute_pipeline_code_sha256() == EXPECTED_M06_CODE_SHA256


def test_a01_integrity_pass_and_detects_corruption_and_row_permutation(synthetic_primary_env: dict, tmp_path: Path) -> None:
    ctx = _make_ctx(synthetic_primary_env)
    rep = run_a01_integrity_audit(ctx, output_dir=tmp_path / "a01_clean")
    assert rep["status"] == "PASS"
    assert rep["working_arrays"]["all_artifacts_alignment_proven"] is True
    assert rep["working_arrays"]["hprr_score_row_alignment_max_abs_diff"] <= 1e-12
    assert rep["working_arrays"]["metric_repro_max_abs_diff"] <= 1e-12

    # Adversarial 1: Corrupt a saved NPY file (SHA-256 mismatch)
    bad_run_1 = tmp_path / "bad_run_corrupt_sha"
    shutil.copytree(synthetic_primary_env["run_dir"], bad_run_1)
    first_npy = sorted((bad_run_1 / ".working_arrays").glob("*.npy"))[0]
    arr = np.load(first_npy)
    arr[0, 0] += 0.12345
    np.save(first_npy, arr)
    rep_bad1 = run_a01_integrity_audit(_make_ctx(synthetic_primary_env, run_dir=bad_run_1))
    assert rep_bad1["status"] == "FAIL"
    assert rep_bad1["working_arrays"]["all_artifacts_alignment_proven"] is False

    # Adversarial 2: Permute rows of an HPRR score matrix AND forge its checkpoint SHA-256 so row count & hash match!
    # A01 MUST STILL FAIL because row-to-customer score-to-metric alignment fails!
    bad_run_2 = tmp_path / "bad_run_permuted_rows"
    shutil.copytree(synthetic_primary_env["run_dir"], bad_run_2)
    score_npy = sorted((bad_run_2 / ".working_arrays").glob("*__scores.npy"))[0]
    s_arr = np.load(score_npy)
    s_perm = s_arr[::-1].copy()
    np.save(score_npy, s_perm)
    new_sha = sha256_file(score_npy)
    ckpt_name = score_npy.stem.replace("__scores", "") + ".json"
    ckpt_p = bad_run_2 / "checkpoints" / ckpt_name
    ckpt_data = json.loads(ckpt_p.read_text(encoding="utf-8"))
    ckpt_data["result"]["hprr_scores_sha256"] = new_sha
    ckpt_p.write_text(json.dumps(ckpt_data, indent=2) + "\n", encoding="utf-8")

    rep_bad2 = run_a01_integrity_audit(_make_ctx(synthetic_primary_env, run_dir=bad_run_2))
    assert rep_bad2["status"] == "FAIL"
    assert rep_bad2["working_arrays"]["all_artifacts_alignment_proven"] is False


def test_a02_validation_selection_reproduction_and_tie_tolerance(synthetic_primary_env: dict, tmp_path: Path) -> None:
    # 1. Pure unit test of 1e-6 tie boundary and deterministic_proposed_v2 vs fit_seconds
    cands = [
        {"configuration_id": "cfg_b", "status": "TRAINED", "validation_ndcg@5": 0.5000000, "parameter_complexity": 50, "fit_seconds": 1.0},
        {"configuration_id": "cfg_a", "status": "TRAINED", "validation_ndcg@5": 0.4999991, "parameter_complexity": 50, "fit_seconds": 5.0},
        {"configuration_id": "cfg_c", "status": "TRAINED", "validation_ndcg@5": 0.4999985, "parameter_complexity": 10, "fit_seconds": 0.2},
    ]
    sel_v2 = independent_select_winner(cands, tie_tol=1e-6, policy="deterministic_proposed_v2")
    sel_leg = independent_select_winner(cands, tie_tol=1e-6, policy="validated_m04_fit_seconds")
    assert sel_v2["within_tol_ids"] == ["cfg_a", "cfg_b"]  # cfg_c is 1.5e-6 below best -> outside tol!
    assert sel_v2["outside_tol_ids"] == ["cfg_c"]
    assert sel_v2["winner_configuration_id"] == "cfg_a"  # lexical tie-break!
    assert sel_leg["winner_configuration_id"] == "cfg_b"  # faster fit_seconds wins under legacy!
    assert sel_v2["timing_sensitive_under_legacy_fit_seconds"] is True

    # 2. Full reproduction on synthetic primary run
    ctx = _make_ctx(synthetic_primary_env)
    out = run_a02_validation_audit(ctx, output_dir=tmp_path / "a02")
    assert out["audit_report"]["status"] == "PASS"
    assert out["audit_report"]["all_winners_reproduced_exactly"] is True
    assert len(out["winners_df"]) == len(ALL_MODEL_FAMILIES)


def test_a03_independent_statistical_reproduction_and_alignment_guard(synthetic_primary_env: dict, tmp_path: Path) -> None:
    # Guard against misaligned customer IDs across seeds
    with pytest.raises(AlignmentVerificationError):
        _aggregate_customer_seeds(
            [np.array([0.1, 0.2]), np.array([0.3, 0.4])],
            [("U1", "U2"), ("U2", "U1")],
        )

    # Exact Holm step-down check: sorted 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> max(0.09,0.08)=0.09, 0.20*1=0.20
    adj = independent_holm_adjust([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])

    # Full reproduction on synthetic primary run
    ctx = _make_ctx(synthetic_primary_env)
    out = run_a03_statistical_reproduction(ctx, output_dir=tmp_path / "a03")
    rep = out["report"]
    assert rep["status"] == "PASS"
    assert rep["outer_reproduction_max_abs_diff"] <= 1e-12
    assert rep["ablation_reproduction_max_abs_diff"] <= 1e-12
    assert rep["seed_pseudoreplication_prevented"] is True
    assert "hprr_vs_gru_non_significance_is_not_equivalence" in rep["scientific_interpretation_guardrails"]


def test_a04_ap7_map7_edge_cases_and_scalar_oracle(synthetic_primary_env: dict, tmp_path: Path) -> None:
    # Hand-crafted 4 users covering |R|=0, |R|=3 (<7), |R|=7, |R|=10 (>7), plus short list (len=4)
    n_items = 12
    truth = np.zeros((4, n_items), dtype=bool)
    truth[1, [0, 2, 5]] = True                        # |R|=3
    truth[2, [0, 1, 2, 3, 4, 5, 6]] = True            # |R|=7
    truth[3, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] = True   # |R|=10 > 7 -> denominator min(7, 10) = 7!

    recs = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6],     # u0: empty truth -> all 0.0
            [0, 1, 2, 3, -1, -1, -1],  # u1: short list len=4, hits at ranks 1,3 -> P@7=2/7, R@7=2/3, AP@7=(1/1 + 2/3)/3
            [0, 1, 2, 3, 4, 5, 6],     # u2: perfect top-7 -> all 1.0
            [0, 1, 2, 3, 4, 5, 6],     # u3: 7 hits out of 10 -> P@7=1.0, R@7=0.7, NDCG@7=1.0, AP@7=1.0!
        ],
        dtype=np.int64,
    )
    vec = evaluate_vectorized_at_k(recs, truth, top_k=7)
    ora = evaluate_independent_scalar_at_k(recs, truth, top_k=7)
    assert float(np.max(np.abs(vec - ora))) <= 1e-12
    assert np.all(vec[0] == 0.0)
    assert np.isclose(vec[1, 0], 2.0 / 7.0)
    assert np.isclose(vec[1, 1], 2.0 / 3.0)
    assert np.isclose(vec[1, 3], (1.0 + 2.0 / 3.0) / 3.0)
    assert np.allclose(vec[2], [1.0, 1.0, 1.0, 1.0, 1.0])
    assert np.allclose(vec[3], [1.0, 0.7, 1.0, 1.0, 1.0])

    # Run A04 on synthetic primary run
    ctx = _make_ctx(synthetic_primary_env)
    out = run_a04_top7_evaluation(ctx, output_dir=tmp_path / "a04")
    assert out["feasibility"]["status"] == "PASS"
    assert out["feasibility"]["scalar_oracle_max_abs_diff"] <= 1e-12
    assert out["feasibility"]["per_family"]["hprr"]["fully_recoverable_without_retraining"] is True
    assert set(out["top7_df"]["population_scope"].unique()) == {"p3_all", "adopter_conditional"}


def test_a05_candidate_distributions_and_theoretical_precision_ceilings(synthetic_primary_env: dict, tmp_path: Path) -> None:
    elig = np.array(
        [
            [False, False, False, False, False, False, False, False],  # 0 candidates
            [True, True, True, False, False, False, False, False],     # 3 candidates (<5, <7)
            [True, True, True, True, True, True, False, False],        # 6 candidates (<7)
            [True, True, True, True, True, True, True, True],          # 8 candidates
        ],
        dtype=bool,
    )
    truth = np.array(
        [
            [False, False, False, False, False, False, False, False],  # 0 rel
            [True, True, False, False, False, False, False, False],    # 2 rel -> P@5_max=2/5, P@7_max=2/7
            [True, True, True, True, True, True, False, False],        # 6 rel -> P@5_max=1.0, P@7_max=6/7
            [True, True, True, True, True, True, True, True],          # 8 rel -> P@5_max=1.0, P@7_max=1.0
        ],
        dtype=bool,
    )
    d = compute_candidate_distribution_stats(elig.sum(axis=1))
    assert d["n_zero_candidates"] == 1
    assert d["n_lt_5_candidates"] == 2
    assert d["n_lt_7_candidates"] == 3

    c = compute_theoretical_precision_ceilings(truth, elig)
    assert np.isclose(c["p5_max_p3"], (0.0 + 0.4 + 1.0 + 1.0) / 4.0)
    assert np.isclose(c["p7_max_p3"], (0.0 + 2.0 / 7.0 + 6.0 / 7.0 + 1.0) / 4.0)
    assert np.isclose(c["p5_max_adopter_conditional"], (0.4 + 1.0 + 1.0) / 3.0)

    # End-to-end on synthetic primary run (asserts observed <= ceiling!)
    ctx = _make_ctx(synthetic_primary_env)
    a04_out = run_a04_top7_evaluation(ctx)
    out = run_a05_candidate_and_ceiling_analysis(ctx, output_dir=tmp_path / "a05", top7_df=a04_out["top7_df"])
    assert not out["candidate_distributions_df"].empty
    assert not out["theoretical_ceilings_df"].empty
    checked = out["theoretical_ceilings_df"]["observed_p5_le_ceiling"].dropna()
    assert bool(checked.all())


def test_a06_history_stratification_and_a07_popularity_drift(synthetic_primary_env: dict, tmp_path: Path) -> None:
    # Verify stratum labels cleanly separate 0, 1, >=2 AND verify 0 prior acquisitions != 0 owned products
    strata = assign_history_stratum(np.array([0, 1, 2, 5]))
    assert list(strata) == [
        "0_prior_acquisitions",
        "1_prior_acquisition",
        "2_or_more_prior_acquisitions",
        "2_or_more_prior_acquisitions",
    ]
    from digital_4739767_m4.temporal_panel import STRICT_PRIMARY_POLICY, build_as_of_bundle

    mini_panel = pd.DataFrame(
        [
            {"customer_id": "U_OWNED_NO_ACQ", "date_int": 20150128, "age": 35.0, "seniority_months": 10.0, "p0": 1.0, "p1": 1.0, "p2": 0.0},
            {"customer_id": "U_OWNED_NO_ACQ", "date_int": 20150228, "age": 35.0, "seniority_months": 11.0, "p0": 1.0, "p1": 1.0, "p2": 0.0},
        ]
    )
    b_mini = build_as_of_bundle(mini_panel, 20150228, ("p0", "p1", "p2"), policy=STRICT_PRIMARY_POLICY)
    prior_cnt = compute_prior_acquisition_counts(b_mini, np.array([0], dtype=np.int64))
    assert int(prior_cnt[0]) == 0  # 0 observed acquisitions despite owning 2 products!
    assert int((b_mini.ownership_state[0] == 1).sum()) == 2

    ctx = _make_ctx(synthetic_primary_env)
    df6 = run_a06_history_stratification(ctx, output_dir=tmp_path / "a06", ci_min_n=5)
    assert set(df6["population_scope"].unique()) == {"p3_all", "adopter_conditional"}
    assert set(df6["history_stratum"].unique()) == {
        "0_prior_acquisitions",
        "1_prior_acquisition",
        "2_or_more_prior_acquisitions",
    }
    assert (df6["n_users"] > 0).any()
    assert "mean_owned_products_at_cutoff" in df6.columns

    out7 = run_a07_popularity_drift(ctx, output_dir=tmp_path / "a07")
    assert out7["drift_analysis"]["status"] == "PASS"
    assert not out7["monthly_distributions_df"].empty
    assert "seasonality" in out7["drift_analysis"]["methodological_disclaimer_drift_vs_seasonality"].lower()


def test_a08_mcnba_factorial_pareto_2d_3d_and_category_caps(synthetic_primary_env: dict, tmp_path: Path) -> None:
    # 1. Pure unit test proving 2D vs 3D Pareto frontier distinction
    pts = pd.DataFrame(
        [
            {"id": "A", "ndcg@5": 0.80, "ncv@5": 0.50, "coverage": 0.50},
            {"id": "B", "ndcg@5": 0.70, "ncv@5": 0.75, "coverage": 0.60},
            {"id": "C", "ndcg@5": 0.65, "ncv@5": 0.70, "coverage": 0.95},  # Dominated by B in 2D, non-dominated in 3D!
        ]
    )
    p2 = extract_pareto_frontier(pts, maximize_cols=("ndcg@5", "ncv@5"))
    p3 = extract_pareto_frontier(pts, maximize_cols=("ndcg@5", "ncv@5", "coverage"))
    assert set(p2["id"]) == {"A", "B"}
    assert set(p3["id"]) == {"A", "B", "C"}

    # 2. Pure unit test for soft category cap backfill & short lists
    products = pd.DataFrame(
        [
            {"product_id": f"p{i}", "category": "cat_a" if i < 4 else "cat_b", "expected_margin": 50.0, "contact_cost": 5.0, "min_age": 18, "max_age": 70}
            for i in range(6)
        ]
    )
    scores = np.array([[0.9, 0.85, 0.8, 0.75, 0.5, 0.4], [0.9, 0.85, 0.8, 0.75, 0.5, 0.4]], dtype=np.float64)
    elig = np.array([[True, True, True, True, True, True], [True, True, False, False, False, False]], dtype=bool)
    pout_cap1 = apply_mc_nba_policy(
        scores, elig, products, value_weight=0.0, apply_age_rules=False, max_per_category=1, top_n=5
    )
    assert pout_cap1.short_list_count == 1  # user 1 has only 2 eligible items!
    assert pout_cap1.filled_after_cap_count >= 1  # cap=1 with 2 categories must backfill slots 3..5 for user 0!
    assert pout_cap1.list_lengths[0] == 5 and pout_cap1.list_lengths[1] == 2

    # 3. Full A08 on synthetic primary run (reuses saved HPRR scores, verifies historical cap=2 match!)
    ctx = _make_ctx(synthetic_primary_env)
    out8 = run_a08_mcnba_factorial(ctx, output_dir=tmp_path / "a08")
    diag = out8["short_list_diagnostics"]
    assert diag["status"] == "PASS"
    assert diag["hprr_retraining_performed"] is False
    assert diag["mcnba_evaluations_completed"] == diag["expected_mcnba_factorial_count"]
    assert diag["historical_reproduction"]["all_within_tolerance"] is True
    assert diag["total_eligibility_violations"] == 0
    assert not out8["pareto_2d_df"].empty
    assert not out8["pareto_3d_df"].empty
    assert not out8["policy_paired_df"].empty


def test_a09_hprr_blend_identity_and_readonly_cache_recovery(synthetic_primary_env: dict, tmp_path: Path) -> None:
    ctx = _make_ctx(synthetic_primary_env)
    out9 = run_a09_hprr_blend_audit(ctx, output_dir=tmp_path / "a09")
    summ = out9["audit_summary"]
    assert summ["status"] == "PASS"
    if summ["selected_auxiliary_weight_is_zero"]:
        # Mathematical identity verified!
        assert summ["full_vs_logistic_only_max_abs_diff"] <= 1e-12
        # Zero-retraining recovery from read-only cache succeeded!
        assert summ["component_recovery_status"] == "RECOVERED_READONLY_ZERO_RETRAINING"
        assert set(out9["blend_df"]["auxiliary_weight"].unique()) == {0.0, 0.1, 0.2, 0.5, 1.0}
    else:
        # Must refuse inversion when selected weight != 0!
        assert summ["component_recovery_status"] == "NOT_RECOVERABLE_DEFERRED_TO_LOT_B_B03"
        assert out9["blend_df"].empty


def test_readonly_lot_a_causes_zero_mutation_of_primary_run_and_cache(synthetic_primary_env: dict) -> None:
    """Running A01-A09 must NOT modify or add a single byte in primary_run_opt_b or private_scientific_cache_opt_b."""
    after_run = _snapshot_tree_hashes(synthetic_primary_env["run_dir"])
    after_cache = _snapshot_tree_hashes(synthetic_primary_env["cache_dir"])
    assert after_run == synthetic_primary_env["primary_run_snapshot"]
    assert after_cache == synthetic_primary_env["primary_cache_snapshot"]
