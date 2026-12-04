"""Targeted synthetic tests for DIGITAL-4739767 Mission 08-A (Tasks A, B, C, D, authorization gate, K=5 gate, resume, privacy)."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.constants import CANONICAL_PRODUCT_IDS
from digital_4739767_m4.orchestrator import atomic_write_json, compute_pipeline_code_sha256, sha256_file
from digital_4739767_m4.pipeline_runner import (
    ALL_MODEL_FAMILIES,
    RuntimeHardwarePolicy,
    ScientificPipelineRunner,
    build_immutable_run_config,
    generate_synthetic_panel,
)
from digital_4739767_m7c.a04_top7_metrics import run_a04_top7_evaluation
from digital_4739767_m7c.b01_ownership_gbdt import run_b01_ownership_gbdt_experiment
from digital_4739767_m7c.b03_targeted_regeneration import build_b03_minimal_regeneration_plan, run_b03_targeted_regeneration
from digital_4739767_m7c.common import (
    EXPECTED_M06_CODE_SHA256,
    AlignmentVerificationError,
    PrimaryRunContext,
    StageInterruptedForResumeTest,
    scan_csv_for_privacy,
)
from digital_4739767_m8a.common import (
    OWNERSHIP_GBDT_14_CONFIG,
    B01ArtifactLoader,
    K5ConsistencyGateError,
    build_m08a_authorization_template,
    validate_m08a_refit_authorization,
    verify_ownership_gbdt_14_config,
)
from digital_4739767_m8a.task_a_b01_top7 import run_task_a_b01_top7
from digital_4739767_m8a.task_b_gbdt_vs_gru import run_task_b_gbdt_vs_gru
from digital_4739767_m8a.task_c_historical_recency import run_task_c_historical_profile_recency
from digital_4739767_m8a.task_d_gbdt_policies import run_task_d_gbdt_policies


def _load_script_module(script_name: str):
    cand = ROOT / "scripts" / "enset_operators" / script_name
    target = cand if cand.is_file() else (ROOT / "scripts" / script_name)
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), target)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int, int]]:
    snap: dict[str, tuple[str, int, int]] = {}
    if not root.exists():
        return snap
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (sha256_file(p), st.st_size, st.st_mtime_ns)
    return snap


@pytest.fixture(scope="module")
def synthetic_m08a_env(tmp_path_factory):
    """Build a complete synthetic 06-OPT-B primary run (8 families) + 07-C A04/B03 + 07-C B01 (ownership_gbdt_14)."""
    base = tmp_path_factory.mktemp("m08a_synth")
    panel_df, products_df, product_ids = generate_synthetic_panel(
        n_users=140, n_products=12, seed=71
    )

    full_plan = json.loads((ROOT / "HYPERPARAMETER_SEARCH_PLAN.json").read_text(encoding="utf-8"))
    mini_plan = copy.deepcopy(full_plan)
    mini_plan["outer_cutoffs"] = ["2015-11-28", "2015-12-28"]
    mini_plan["fit_seeds"] = [42, 123]
    mini_plan["tuning_seeds"] = [42]
    mini_plan["hprr_ablations"] = ["full", "logistic_only", "auxiliary_only"]
    for fam, cfgs in mini_plan["explicit_configurations"].items():
        if fam == "hprr":
            c0 = next(c for c in cfgs if c["configuration_id"] == "hprr_24")
            mini_plan["explicit_configurations"][fam] = [c0]
        elif fam == "sequential_gru":
            sub = copy.deepcopy(cfgs[:1])
            sub[0]["max_epochs"] = 2
            sub[0]["batch_size"] = 32
            mini_plan["explicit_configurations"][fam] = sub
        elif fam == "gradient_boosting":
            sub = copy.deepcopy(cfgs[:1])
            sub[0]["max_iter"] = 15
            mini_plan["explicit_configurations"][fam] = sub
        else:
            mini_plan["explicit_configurations"][fam] = cfgs[:1]

    primary_run_dir = base / "primary_run_opt_b"
    primary_cache_dir = base / "private_scientific_cache_opt_b"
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
        p3_max_users=110,
        max_positive_pairs=40,
        negatives_per_positive=2,
        bootstrap_replications=50,
        permutation_replications=99,
        enforce_scalar_oracle_check=True,
        tie_break_policy="deterministic_proposed_v2",
        enable_persistent_cache=True,
        persistent_cache_dir=str(primary_cache_dir),
        persistent_cache_max_disk_gib=2.0,
        parallel_workers=1,
        threads_per_worker=2,
    )
    run_cfg = build_immutable_run_config(
        run_id="synth_m08a_primary",
        stage="synthetic_m08a_fixture",
        mode="synthetic_smoke",
        seed=71,
        search_plan=mini_plan,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_statistics=True,
        run_negative_sampling_comparisons=False,
    )
    runner = ScientificPipelineRunner(
        run_dir=primary_run_dir,
        run_config=run_cfg,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        search_plan=mini_plan,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_negative_sampling_comparisons=False,
        run_statistics=True,
    )
    runner.run()

    ctx = PrimaryRunContext(
        primary_run_dir=primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=primary_cache_dir,
        search_plan=mini_plan,
    )

    # Run Mission 07-C A04 + B03 so all 8 baseline families have verified K=7 metrics
    a04_dir = base / "m07c_lot_a_a04"
    a04_out = run_a04_top7_evaluation(ctx, output_dir=a04_dir)
    b03_plan = build_b03_minimal_regeneration_plan(
        ctx,
        a04_out["feasibility"],
        {"requires_lot_b_b03": False},
    )
    b03_dir = base / "m07c_lot_b_b03"
    b03_cache = base / "m07c_b03_cache"
    run_b03_targeted_regeneration(ctx, b03_dir, b03_cache, b03_plan)

    # Run Mission 07-C B01 using strictly the winning ownership_gbdt_14 configuration
    b01_dir = base / "m07c_lot_b_b01"
    b01_plan = {
        "schema_version": "0.7.0-c-b01-v1",
        "family": "ownership_history_gbdt",
        "comparator_preserved_separately": "gradient_boosting",
        "selection_origin": "2015-07-28",
        "outer_cutoffs": ["2015-11-28", "2015-12-28"],
        "outer_horizon_months": 4,
        "tuning_seeds": [42],
        "fit_seeds": [42, 123],
        "tie_break_policy": "deterministic_proposed_v2",
        "tie_tol": 1e-6,
        "max_configs_budget": 24,
        "total_configs": 1,
        "explicit_configurations": [copy.deepcopy(OWNERSHIP_GBDT_14_CONFIG)],
    }
    run_b01_ownership_gbdt_experiment(ctx, b01_dir, search_plan_b01=b01_plan, max_positive_pairs=400)

    return {
        "base": base,
        "panel_df": panel_df,
        "products_df": products_df,
        "product_ids": product_ids,
        "mini_plan": mini_plan,
        "primary_run_dir": primary_run_dir,
        "primary_cache_dir": primary_cache_dir,
        "a04_top7_csv": a04_dir / "TOP7_METRICS.csv",
        "b03_top7_csv": b03_dir / "B03_REGENERATED_TOP7_METRICS.csv",
        "b01_run_dir": b01_dir,
    }


def _make_ctx(env: dict) -> PrimaryRunContext:
    return PrimaryRunContext(
        primary_run_dir=env["primary_run_dir"],
        panel_df=env["panel_df"],
        products_df=env["products_df"],
        product_ids=env["product_ids"],
        primary_cache_dir=env["primary_cache_dir"],
        search_plan=env["mini_plan"],
    )


def test_m08a_01_frozen_core_sha256_and_config_immutability():
    assert compute_pipeline_code_sha256() == EXPECTED_M06_CODE_SHA256

    plan = json.loads((ROOT / "OWNERSHIP_GBDT_SEARCH_PLAN.json").read_text(encoding="utf-8"))
    cfg14 = next(c for c in plan["explicit_configurations"] if c["configuration_id"] == "ownership_gbdt_14")
    verify_ownership_gbdt_14_config(cfg14)
    verify_ownership_gbdt_14_config(OWNERSHIP_GBDT_14_CONFIG)

    for key, bad_val in (
        ("configuration_id", "ownership_gbdt_13"),
        ("max_iter", 200),
        ("learning_rate", 0.10),
        ("max_leaf_nodes", 63),
        ("l2_regularization", 0.5),
        ("min_samples_leaf", 25),
    ):
        altered = dict(OWNERSHIP_GBDT_14_CONFIG)
        altered[key] = bad_val
        with pytest.raises(ValueError, match="ownership_gbdt_14"):
            verify_ownership_gbdt_14_config(altered)


def test_m08a_02_authorization_gate_locked_by_default_and_path_isolation(tmp_path):
    prot_primary = tmp_path / "primary_run_opt_b"
    prot_cache = tmp_path / "private_scientific_cache_opt_b"
    prot_b01 = tmp_path / "m07c_b01"
    for d in (prot_primary, prot_cache, prot_b01):
        d.mkdir(parents=True)

    inv_path = tmp_path / "M08A_INVENTORY_REPORT.json"
    atomic_write_json(inv_path, {"status": "PASS"})
    inv_sha = sha256_file(inv_path)

    out_dir = tmp_path / "m08a_out"
    priv_dir = tmp_path / "m08a_priv_scores"

    # 1. Locked without unlock flag
    with pytest.raises(PermissionError, match="LOCKED"):
        validate_m08a_refit_authorization(
            unlock_flag=False,
            authorization_path=None,
            output_dir=out_dir,
            private_scores_dir=priv_dir,
            protected_paths=[prot_primary, prot_cache, prot_b01],
            inventory_report_path=inv_path,
        )

    # 2. Path isolation blocks overlap with primary_run, cache, or b01_run
    with pytest.raises(PermissionError, match="overlaps protected"):
        validate_m08a_refit_authorization(
            unlock_flag=True,
            authorization_path=None,
            output_dir=prot_b01 / "sub",
            private_scores_dir=priv_dir,
            protected_paths=[prot_primary, prot_cache, prot_b01],
            inventory_report_path=inv_path,
        )

    # 3. Unapproved template rejected
    tpl = build_m08a_authorization_template(inventory_report_sha256=inv_sha, refits_needed=9)
    auth_path = tmp_path / "auth.json"
    atomic_write_json(auth_path, tpl)
    with pytest.raises(PermissionError, match="approved must be strictly true"):
        validate_m08a_refit_authorization(
            unlock_flag=True,
            authorization_path=auth_path,
            output_dir=out_dir,
            private_scores_dir=priv_dir,
            protected_paths=[prot_primary, prot_cache, prot_b01],
            inventory_report_path=inv_path,
        )

    # 4. Signed receipt with >9 fits or wrong config rejected
    signed = dict(tpl)
    signed["approved"] = True
    signed["approver_name"] = "PI Scientific Lead"
    signed["approved_at_utc"] = "2026-12-02T22:30:00Z"
    signed_bad = dict(signed, max_allowed_fits=10)
    atomic_write_json(auth_path, signed_bad)
    with pytest.raises(PermissionError, match="max_allowed_fits"):
        validate_m08a_refit_authorization(
            unlock_flag=True,
            authorization_path=auth_path,
            output_dir=out_dir,
            private_scores_dir=priv_dir,
            protected_paths=[prot_primary, prot_cache, prot_b01],
            inventory_report_path=inv_path,
        )

    # 5. Valid signed receipt passes
    atomic_write_json(auth_path, signed)
    rec = validate_m08a_refit_authorization(
        unlock_flag=True,
        authorization_path=auth_path,
        output_dir=out_dir,
        private_scores_dir=priv_dir,
        protected_paths=[prot_primary, prot_cache, prot_b01],
        inventory_report_path=inv_path,
    )
    assert rec["status"] == "AUTHORIZED"
    assert rec["max_allowed_fits"] == 9


def test_m08a_03_task_a_full_k5_gate_resume_top7_and_9_model_merge(synthetic_m08a_env, tmp_path):
    ctx = _make_ctx(synthetic_m08a_env)
    b01_loader = B01ArtifactLoader(synthetic_m08a_env["b01_run_dir"])
    out_dir = tmp_path / "task_a_out"
    priv_dir = tmp_path / "private_scores_do_not_export"

    # Interrupt after 2 of 4 synthetic outer fits, then resume cleanly!
    with pytest.raises(StageInterruptedForResumeTest):
        run_task_a_b01_top7(
            ctx,
            b01_loader,
            output_dir=out_dir,
            private_scores_dir=priv_dir,
            m07c_a04_top7_csv=synthetic_m08a_env["a04_top7_csv"],
            m07c_b03_top7_csv=synthetic_m08a_env["b03_top7_csv"],
            max_positive_pairs=400,
            interrupt_after_steps=2,
        )

    res = run_task_a_b01_top7(
        ctx,
        b01_loader,
        output_dir=out_dir,
        private_scores_dir=priv_dir,
        m07c_a04_top7_csv=synthetic_m08a_env["a04_top7_csv"],
        m07c_b03_top7_csv=synthetic_m08a_env["b03_top7_csv"],
        max_positive_pairs=400,
    )
    rep = res["k5_report"]
    assert rep["status"] == "PASS"
    assert rep["all_k5_gates_passed"] is True
    assert rep["max_k5_per_user_abs_diff"] <= 1e-12
    assert rep["max_k7_scalar_oracle_abs_diff"] <= 1e-12
    assert rep["fresh_fits_executed_this_invocation"] == 2  # First 2 reused from checkpoints!
    assert sum(1 for c in rep["per_run_checks"] if c["checkpoint_reused_on_resume"]) == 2
    assert (priv_dir / "PRIVATE_SCORES_DO_NOT_EXPORT.txt").is_file()

    df7 = res["complete_top7_df"]
    assert len(df7["family"].unique()) == 9
    assert "ownership_history_gbdt" in set(df7["family"].unique())
    assert set(df7["population_scope"].unique()) == {"p3_all", "adopter_conditional"}
    assert {"per_seed", "seed_mean", "pooled_3_origins_mean"} <= set(df7["aggregation_level"].unique())
    assert scan_csv_for_privacy(out_dir / "COMPLETE_TOP7_BENCHMARK.csv") == []

    # Verify zero-refit recovery when existing scores are supplied
    b01_loader_pre = B01ArtifactLoader(synthetic_m08a_env["b01_run_dir"], existing_scores_dir=priv_dir)
    out_reuse = tmp_path / "task_a_reuse_scores"
    priv_reuse = tmp_path / "private_scores_reuse"
    res2 = run_task_a_b01_top7(
        ctx,
        b01_loader_pre,
        output_dir=out_reuse,
        private_scores_dir=priv_reuse,
        allow_refit=False,
        max_positive_pairs=400,
    )
    assert res2["k5_report"]["fresh_fits_executed_this_invocation"] == 0
    assert res2["k5_report"]["max_k5_per_user_abs_diff"] <= 1e-12


def test_m08a_04_task_a_k5_gate_aborts_immediately_on_mismatch_or_tampered_sha(synthetic_m08a_env, tmp_path):
    import shutil

    # Copy B01 run into tmp_path so we can tamper safely without touching fixture
    b01_copy = tmp_path / "b01_tampered"
    shutil.copytree(synthetic_m08a_env["b01_run_dir"], b01_copy)
    ctx = _make_ctx(synthetic_m08a_env)

    # 1. Tamper NPY without updating checkpoint SHA-256 -> AlignmentVerificationError BEFORE fitting!
    step_id = "b01_outer_orig_20151128_cfg_ownership_gbdt_14_seed_42"
    pu_path = b01_copy / ".working_arrays_b01" / f"{step_id}_pu.npy"
    arr = np.load(pu_path, allow_pickle=False).copy()
    arr[0, 2] = 0.0 if arr[0, 2] > 0.25 else 0.75
    np.save(pu_path, arr)

    b01_loader = B01ArtifactLoader(b01_copy)
    with pytest.raises(AlignmentVerificationError, match="SHA-256 mismatch"):
        run_task_a_b01_top7(
            ctx,
            b01_loader,
            output_dir=tmp_path / "out_sha_fail",
            private_scores_dir=tmp_path / "priv_sha_fail",
            max_positive_pairs=400,
        )

    # 2. Update checkpoint hash so SHA passes, forcing K=5 numeric mismatch -> immediate K5ConsistencyGateError!
    ckpt_p = b01_copy / ".m07c_checkpoints" / f"{step_id}.json"
    rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
    rec["output_file_sha256"][f".working_arrays_b01/{step_id}_pu.npy"] = sha256_file(pu_path)
    atomic_write_json(ckpt_p, rec)

    out_k5_fail = tmp_path / "out_k5_fail"
    priv_k5_fail = tmp_path / "priv_k5_fail"
    with pytest.raises(K5ConsistencyGateError, match="ABORTED IMMEDIATELY"):
        run_task_a_b01_top7(
            ctx,
            B01ArtifactLoader(b01_copy),
            output_dir=out_k5_fail,
            private_scores_dir=priv_k5_fail,
            max_positive_pairs=400,
        )
    fail_rep = json.loads((out_k5_fail / "B01_K5_CONSISTENCY_REPORT.json").read_text(encoding="utf-8"))
    assert fail_rep["status"] == "FAIL"
    assert fail_rep["aborted_immediately"] is True
    assert fail_rep["failed_at_origin"] == 20151128
    assert fail_rep["failed_at_seed"] == 42
    assert not list(priv_k5_fail.glob("*.npy")) if priv_k5_fail.exists() else True


def test_m08a_05_task_b_gbdt_vs_gru_paired_clustered_holm_and_parity(synthetic_m08a_env, tmp_path):
    ctx = _make_ctx(synthetic_m08a_env)
    b01_loader = B01ArtifactLoader(synthetic_m08a_env["b01_run_dir"])
    out_dir = tmp_path / "task_b_out"

    res = run_task_b_gbdt_vs_gru(ctx, b01_loader, output_dir=out_dir)
    df = res["comparison_df"]
    summ = res["summary"]

    assert summ["status"] == "PASS"
    assert summ["retraining_performed"] is False
    assert summ["prior_mission_statistics_modified"] is False
    assert summ["prior_m07c_b01_parity_check"]["checked"] is True
    assert summ["prior_m07c_b01_parity_check"]["within_tol"] is True
    assert summ["prior_m07c_b01_parity_check"]["max_abs_diff"] <= 1e-12

    gru_pooled = df.loc[(df["model_b"] == "sequential_gru") & (df["scope"] == "multi_origin_customer_clustered")]
    assert len(gru_pooled) == 1
    row = gru_pooled.iloc[0]
    assert row["analysis_role"] == "complementary_post_primary_analysis"
    assert bool(row["prior_mission_statistics_modified"]) is False
    assert bool(row["absence_of_significance_is_not_equivalence"]) is True
    assert row["origin_weighting"] == "equal_origin_weight"
    assert int(row["holm_family_3_comparators_size"]) == 3
    assert int(row["holm_family_gru_only_size"]) == 1
    assert abs(float(row["holm_adjusted_p_gru_only"]) - float(row["raw_p"])) <= 1e-12
    assert float(row["holm_adjusted_p_family_3_comparators"]) >= float(row["raw_p"]) - 1e-12
    assert scan_csv_for_privacy(out_dir / "OWNERSHIP_GBDT_GRU_COMPARISON.csv") == []


def test_m08a_06_task_c_historical_recency_exact_counts_and_distributions(tmp_path):
    # Construct controlled historical dataset:
    # 100 canonical cohort users:
    # - 0..79 (80 users): present in Oct profiles (seen at 2015-10-28)
    # - 80..91 (12 users): absent from Oct profiles, observed between Nov 2015 and Jan 2016:
    #     - 80..86 (7 users): last snapshot = 2016-01-28 (recency = 0m)
    #     - 87..89 (3 users): last snapshot = 2015-12-28 (recency = 1m)
    #     - 90..91 (2 users): last snapshot = 2015-11-28 (recency = 2m)
    # - 92..99 (8 users): absent from Oct profiles, first observed only AFTER 2016-01-28 (2016-02-28 / 2016-03-28)
    cohort_ids = [str(100000 + i) for i in range(100)]
    per_rows = [{"model": "hprr", "customer_id": cid} for cid in cohort_ids]
    per_path = tmp_path / "per_user_metrics_nba.csv"
    pd.DataFrame(per_rows).to_csv(per_path, index=False)

    prof_path = tmp_path / "profiles.csv"
    pd.DataFrame({"customer_id": cohort_ids[:80]}).to_csv(prof_path, index=False)

    prod_cols = [f"ind_{pid}_ult1" for pid in CANONICAL_PRODUCT_IDS]
    raw_rows = []

    def _mk_row(cid: str, dt: str, age="35", sen="12", renta="50000", seg="02 - PARTICULARES"):
        rec = {
            "ncodpers": f"  {cid}",  # space-padded like real train_ver2.csv!
            "fecha_dato": dt,
            "age": age,
            "antiguedad": sen,
            "renta": renta,
            "segmento": seg,
        }
        for pc in prod_cols:
            rec[pc] = "0"
        return rec

    for i in range(80):
        raw_rows.append(_mk_row(cohort_ids[i], "2015-10-28"))
        raw_rows.append(_mk_row(cohort_ids[i], "2016-01-28"))
    # 7 users with last snapshot 2016-01-28 (recency 0m)
    for i in range(80, 84):
        raw_rows.append(_mk_row(cohort_ids[i], "2015-11-28"))
        raw_rows.append(_mk_row(cohort_ids[i], "2015-12-28"))
        raw_rows.append(_mk_row(cohort_ids[i], "2016-01-28"))
    for i in range(84, 87):
        raw_rows.append(_mk_row(cohort_ids[i], "2016-01-28", renta=""))
    # 3 users with last snapshot 2015-12-28 (recency 1m)
    for i in range(87, 90):
        raw_rows.append(_mk_row(cohort_ids[i], "2015-11-28"))
        raw_rows.append(_mk_row(cohort_ids[i], "2015-12-28"))
    # 2 users with last snapshot 2015-11-28 (recency 2m)
    for i in range(90, 92):
        raw_rows.append(_mk_row(cohort_ids[i], "2015-11-28", sen="-999999"))
    # 8 users only observed after cutoff
    for i in range(92, 96):
        raw_rows.append(_mk_row(cohort_ids[i], "2016-02-28"))
    for i in range(96, 100):
        raw_rows.append(_mk_row(cohort_ids[i], "2016-03-28"))

    raw_path = tmp_path / "train_ver2.csv"
    pd.DataFrame(raw_rows).to_csv(raw_path, index=False)

    out_dir = tmp_path / "task_c_out"
    res = run_task_c_historical_profile_recency(
        per_user_metrics_path=per_path,
        profiles_path=prof_path,
        raw_panel_path=raw_path,
        output_dir=out_dir,
        expected_counts={
            "canonical_cohort": 100,
            "profile_absent_oct": 20,
            "observed_after_oct_by_jan_cutoff": 12,
            "observed_only_after_jan_cutoff": 8,
        },
        chunksize=50,
    )
    summ = res["summary"]
    df = res["recency_df"]

    assert summ["status"] == "PASS"
    assert summ["observed_counts"]["canonical_cohort"] == 100
    assert summ["observed_counts"]["profile_present_oct"] == 80
    assert summ["observed_counts"]["profile_absent_oct"] == 20
    assert summ["observed_counts"]["observed_after_oct_by_jan_cutoff"] == 12
    assert summ["observed_counts"]["observed_only_after_jan_cutoff"] == 8
    assert summ["observed_counts"]["never_observed_in_raw_panel"] == 0
    assert summ["artificial_state_reconstruction"] is False
    assert summ["substitute_cohort_used"] is False

    rec_dist = df.loc[df["table_section"] == "last_snapshot_recency_distribution"].set_index("category_key")
    assert int(rec_dist.loc["last_snapshot_20160128", "user_count"]) == 7
    assert int(rec_dist.loc["last_snapshot_20151228", "user_count"]) == 3
    assert int(rec_dist.loc["last_snapshot_20151128", "user_count"]) == 2
    assert abs(summ["recency_summary_801"]["mean_recency_months"] - ((0 * 7 + 1 * 3 + 2 * 2) / 12.0)) <= 1e-12
    assert scan_csv_for_privacy(out_dir / "HISTORICAL_PROFILE_RECENCY.csv") == []


def test_m08a_07_task_c_returns_not_recoverable_without_substitution(tmp_path):
    out_missing = tmp_path / "task_c_missing"
    res = run_task_c_historical_profile_recency(
        per_user_metrics_path=tmp_path / "does_not_exist.csv",
        profiles_path=tmp_path / "profiles.csv",
        raw_panel_path=tmp_path / "train_ver2.csv",
        output_dir=out_missing,
    )
    assert res["summary"]["status"] == "NOT_RECOVERABLE"
    assert res["summary"]["substitute_cohort_used"] is False
    assert (out_missing / "HISTORICAL_PROFILE_RECENCY.csv").is_file()
    df_nr = pd.read_csv(out_missing / "HISTORICAL_PROFILE_RECENCY.csv")
    assert df_nr.iloc[0]["execution_status"] == "NOT_RECOVERABLE"
    assert bool(df_nr.iloc[0]["substitute_cohort_used"]) is False


def test_m08a_08_task_d_policy_factorial_pareto_and_k5_guard(synthetic_m08a_env, tmp_path):
    ctx = _make_ctx(synthetic_m08a_env)
    b01_loader = B01ArtifactLoader(synthetic_m08a_env["b01_run_dir"])

    task_a_dir = tmp_path / "task_a"
    priv_dir = tmp_path / "private_scores_do_not_export"
    run_task_a_b01_top7(ctx, b01_loader, output_dir=task_a_dir, private_scores_dir=priv_dir, max_positive_pairs=400)

    task_d_dir = tmp_path / "task_d"
    res_d = run_task_d_gbdt_policies(
        ctx,
        task_a_k5_report_path=task_a_dir / "B01_K5_CONSISTENCY_REPORT.json",
        private_scores_dir=priv_dir,
        output_dir=task_d_dir,
        b01_loader=b01_loader,
    )
    summ = res_d["summary"]
    pol_df = res_d["policy_df"]
    par_df = res_d["pareto_df"]

    assert summ["status"] == "PASS"
    assert summ["retraining_performed"] is False
    assert summ["distinct_from_published_hprr_mcnba"] is True
    assert summ["no_outer_winner_selected"] is True
    assert summ["total_eligibility_violations"] == 0
    assert summ["mcnba_evaluations_completed"] == 5 * 4 * 2 * len(ctx.outer_origins) * len(ctx.fit_seeds)
    assert summ["mmr_evaluations_completed"] == 5 * 2 * len(ctx.outer_origins) * len(ctx.fit_seeds)
    assert summ["pure_relevance_k5_reconciliation"]["all_within_tolerance"] is True
    assert summ["pure_relevance_k5_reconciliation"]["max_abs_diff"] <= 1e-12

    assert set(pol_df["base_model_family"].unique()) == {"ownership_history_gbdt"}
    assert "pure_relevance_ranking" in set(pol_df["policy_label"].unique())
    assert set(par_df["pareto_dimension"].unique()) == {"2D", "3D"}

    # Verify strict non-domination on pooled 2D & 3D Pareto fronts
    for dim, objs in (("2D", ("ndcg@5", "ncv@5")), ("3D", ("ndcg@5", "ncv@5", "coverage"))):
        sub = par_df.loc[(par_df["pareto_dimension"] == dim) & (par_df["origin_date"] == "pooled_3_origins") & (par_df["eligibility_regime"] == "ownership_only")]
        vals = sub[list(objs)].to_numpy(dtype=np.float64)
        for i in range(len(vals)):
            for j in range(len(vals)):
                if i == j:
                    continue
                dominates = bool(np.all(vals[j] >= vals[i]) and np.any(vals[j] > vals[i]))
                assert not dominates, f"Dominated point found in {dim} Pareto front!"

    assert scan_csv_for_privacy(task_d_dir / "OWNERSHIP_GBDT_POLICY_RESULTS.csv") == []
    assert scan_csv_for_privacy(task_d_dir / "OWNERSHIP_GBDT_PARETO_FRONT.csv") == []

    # Verify fail-closed guard if Task A report status is not PASS
    bad_rep_path = tmp_path / "bad_k5_report.json"
    atomic_write_json(bad_rep_path, {"status": "FAIL", "all_k5_gates_passed": False})
    with pytest.raises(K5ConsistencyGateError):
        run_task_d_gbdt_policies(ctx, task_a_k5_report_path=bad_rep_path, private_scores_dir=priv_dir)


def test_m08a_09_zero_mutation_of_protected_dirs_across_all_tasks(synthetic_m08a_env, tmp_path):
    before_primary = _snapshot_tree(synthetic_m08a_env["primary_run_dir"])
    before_cache = _snapshot_tree(synthetic_m08a_env["primary_cache_dir"])
    before_b01 = _snapshot_tree(synthetic_m08a_env["b01_run_dir"])

    ctx = _make_ctx(synthetic_m08a_env)
    b01_loader = B01ArtifactLoader(synthetic_m08a_env["b01_run_dir"])

    run_task_b_gbdt_vs_gru(ctx, b01_loader, output_dir=tmp_path / "tb")
    run_task_a_b01_top7(
        ctx,
        b01_loader,
        output_dir=tmp_path / "ta",
        private_scores_dir=tmp_path / "private_scores_do_not_export",
        m07c_a04_top7_csv=synthetic_m08a_env["a04_top7_csv"],
        m07c_b03_top7_csv=synthetic_m08a_env["b03_top7_csv"],
        max_positive_pairs=400,
    )
    run_task_d_gbdt_policies(
        ctx,
        task_a_k5_report_path=tmp_path / "ta" / "B01_K5_CONSISTENCY_REPORT.json",
        private_scores_dir=tmp_path / "private_scores_do_not_export",
        output_dir=tmp_path / "td",
        b01_loader=b01_loader,
    )

    assert _snapshot_tree(synthetic_m08a_env["primary_run_dir"]) == before_primary
    assert _snapshot_tree(synthetic_m08a_env["primary_cache_dir"]) == before_cache
    assert _snapshot_tree(synthetic_m08a_env["b01_run_dir"]) == before_b01


def test_m08a_10_export_consolidation_excludes_private_scores_and_blocks_pii(synthetic_m08a_env, tmp_path):
    import zipfile

    s06 = _load_script_module("06_enset_m08a_consolidate_and_export.py")
    ctx = _make_ctx(synthetic_m08a_env)
    b01_loader = B01ArtifactLoader(synthetic_m08a_env["b01_run_dir"])

    run_root = tmp_path / "mission_08_a_runs"
    ta = run_root / "task_a"
    priv = ta / "private_scores_do_not_export"
    tb = run_root / "task_b"
    td = run_root / "task_d"

    run_task_a_b01_top7(ctx, b01_loader, output_dir=ta, private_scores_dir=priv, max_positive_pairs=400)
    run_task_b_gbdt_vs_gru(ctx, b01_loader, output_dir=tb)
    run_task_d_gbdt_policies(
        ctx,
        task_a_k5_report_path=ta / "B01_K5_CONSISTENCY_REPORT.json",
        private_scores_dir=priv,
        output_dir=td,
        b01_loader=b01_loader,
    )

    export_dir = run_root / "export_ok"
    res = s06.consolidate_and_build_m08a_export(
        [ta, tb, td],
        export_dir,
        protected_paths=[synthetic_m08a_env["primary_run_dir"], synthetic_m08a_env["primary_cache_dir"]],
    )
    assert res["status"] == "PASS"
    with zipfile.ZipFile(res["export_zip"], "r") as zf:
        names = zf.namelist()
    assert not any(n.endswith(".npy") or "private_scores_do_not_export" in n or ".m08a_checkpoints" in n for n in names)
    assert any(n.endswith("COMPLETE_TOP7_BENCHMARK.csv") for n in names)
    assert any(n.endswith("OWNERSHIP_GBDT_GRU_COMPARISON.csv") for n in names)
    assert any(n.endswith("OWNERSHIP_GBDT_POLICY_RESULTS.csv") for n in names)
    assert any(n.endswith("OWNERSHIP_GBDT_PARETO_FRONT.csv") for n in names)

    # Injecting a CSV with forbidden individual column must fail closed!
    bad_dir = tmp_path / "bad_pii_src"
    bad_dir.mkdir(parents=True)
    pd.DataFrame({"customer_id": ["1001"], "score": [0.5]}).to_csv(bad_dir / "leak.csv", index=False)
    with pytest.raises(PermissionError, match="privacy firewall"):
        s06.consolidate_and_build_m08a_export([bad_dir], tmp_path / "export_blocked")
