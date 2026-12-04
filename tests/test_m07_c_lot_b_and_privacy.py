"""Synthetic tests for LOT B (B01 zero leakage, B02 deduplication/reuse, B03 K=5 gate), resume, LOT B lock, and export privacy."""
from __future__ import annotations

import copy
import importlib.util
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

from digital_4739767_m4.constants import STATE_NOT_OWNED, STATE_OWNED, STATE_UNKNOWN, TemporalLeakageError
from digital_4739767_m4.negative_sampling import NegativeSamplingConfig, sample_multi_origin_corrected_temporal
from digital_4739767_m4.orchestrator import atomic_write_json, sha256_file
from digital_4739767_m4.pipeline_runner import (
    ALL_MODEL_FAMILIES,
    RuntimeHardwarePolicy,
    ScientificPipelineRunner,
    build_immutable_run_config,
    generate_synthetic_panel,
    mature_training_origins_for_cutoff,
)
from digital_4739767_m4.temporal_panel import STRICT_PRIMARY_POLICY, build_as_of_bundle, extract_horizon_outcomes
from digital_4739767_m7c.a01_integrity import run_a01_integrity_audit
from digital_4739767_m7c.a04_top7_metrics import run_a04_top7_evaluation
from digital_4739767_m7c.a09_hprr_blend_audit import run_a09_hprr_blend_audit
from digital_4739767_m7c.b01_ownership_gbdt import (
    OwnershipHistoryGBDTRanker,
    OwnershipHistorySnapshot,
    build_ownership_gbdt_search_plan,
    run_b01_ownership_gbdt_experiment,
)
from digital_4739767_m7c.b02_positive_sample_size import (
    estimate_b02_positive_sample_feasibility,
    run_b02_positive_sample_size_sensitivity,
)
from digital_4739767_m7c.b03_targeted_regeneration import (
    build_b03_minimal_regeneration_plan,
    run_b03_targeted_regeneration,
)
from digital_4739767_m7c.common import (
    PrimaryRunContext,
    StageInterruptedForResumeTest,
    audit_export_directory,
)
from digital_4739767_m7c.lot_b_gate import build_lot_b_authorization_template, validate_lot_b_authorization


def _load_script_module(script_name: str):
    cand = ROOT / "scripts" / "enset_operators" / script_name
    target = cand if cand.is_file() else (ROOT / "scripts" / script_name)
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), target)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mini_lot_b_env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    base = tmp_path_factory.mktemp("m07c_lot_b_env")
    run_dir = base / "primary_run_opt_b"
    cache_dir = base / "private_scientific_cache_opt_b"
    panel_df, products_df, product_ids = generate_synthetic_panel(n_users=130, n_products=10, seed=20261202)
    full_plan = json.loads((ROOT / "HYPERPARAMETER_SEARCH_PLAN.json").read_text(encoding="utf-8"))
    plan = copy.deepcopy(full_plan)
    for fam, cfgs in plan["explicit_configurations"].items():
        if fam == "hprr":
            plan["explicit_configurations"][fam] = [next(c for c in cfgs if c["configuration_id"] == "hprr_24")]
        elif fam == "sequential_gru":
            c = dict(cfgs[0])
            c["max_epochs"] = 2
            c["batch_size"] = 32
            plan["explicit_configurations"][fam] = [c]
        elif fam == "gradient_boosting":
            c = dict(cfgs[0])
            c["max_iter"] = 12
            plan["explicit_configurations"][fam] = [c]
        else:
            plan["explicit_configurations"][fam] = [cfgs[0]]
    plan["fit_seeds"] = [42, 123]
    plan["outer_cutoffs"] = ["2015-11-28", "2016-01-28"]
    plan["hprr_ablations"] = ["full", "logistic_only", "auxiliary_only"]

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
        max_positive_pairs=30,
        bootstrap_replications=60,
        permutation_replications=80,
        p3_max_users=100,
        enforce_scalar_oracle_check=True,
        tie_break_policy="deterministic_proposed_v2",
        enable_persistent_cache=True,
        persistent_cache_dir=str(cache_dir),
        persistent_cache_max_disk_gib=2.0,
    )
    rc = build_immutable_run_config(
        run_id="synth_lot_b_primary",
        stage="synthetic_lot_b_fixture",
        mode="synthetic_smoke",
        seed=20261202,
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
    return {
        "base": base,
        "run_dir": run_dir,
        "cache_dir": cache_dir,
        "panel_df": panel_df,
        "products_df": products_df,
        "product_ids": product_ids,
        "search_plan": plan,
    }


def _ctx(env: dict, run_dir: Path | None = None) -> PrimaryRunContext:
    return PrimaryRunContext(
        primary_run_dir=run_dir or env["run_dir"],
        panel_df=env["panel_df"],
        products_df=env["products_df"],
        product_ids=env["product_ids"],
        primary_cache_dir=env["cache_dir"],
        search_plan=env["search_plan"],
    )


def test_b01_ownership_gbdt_zero_temporal_leakage_and_unknown_preservation(mini_lot_b_env: dict, tmp_path: Path) -> None:
    panel_orig = mini_lot_b_env["panel_df"].copy()
    product_ids = mini_lot_b_env["product_ids"]
    cutoff = 20151128

    # Inject explicit NaN (STATE_UNKNOWN) in pre-cutoff panel for user 0 at lag 1 and origin
    panel_orig.loc[(panel_orig["customer_id"] == "SYN_000000") & (panel_orig["date_int"] == cutoff), product_ids[0]] = np.nan

    # Perturb EVERY future row (date_int > cutoff) drastically!
    panel_perturbed = panel_orig.copy()
    fut_mask = panel_perturbed["date_int"] > cutoff
    for pid in product_ids:
        panel_perturbed.loc[fut_mask, pid] = 1.0
    panel_perturbed.loc[fut_mask, "age"] = 99.0
    panel_perturbed.loc[fut_mask, "income"] = 1e9

    b1 = build_as_of_bundle(panel_orig, cutoff, product_ids, policy=STRICT_PRIMARY_POLICY)
    b2 = build_as_of_bundle(panel_perturbed, cutoff, product_ids, policy=STRICT_PRIMARY_POLICY)
    snap1, _ = OwnershipHistorySnapshot.from_panel(panel_orig, b1)
    snap2, _ = OwnershipHistorySnapshot.from_panel(panel_perturbed, b2)

    u_all = np.arange(len(b1.customer_ids), dtype=np.int64)
    j_zero = np.zeros(len(b1.customer_ids), dtype=np.int64)
    x1 = snap1.build_pair_matrix(u_all, j_zero)
    x2 = snap2.build_pair_matrix(u_all, j_zero)
    np.testing.assert_array_equal(np.isnan(x1), np.isnan(x2))
    np.testing.assert_array_equal(np.nan_to_num(x1, nan=-999.0), np.nan_to_num(x2, nan=-999.0))

    # Unknown ownership at t0 MUST remain NaN (never converted to 0.0!)
    u0_idx = b1.customer_ids.index("SYN_000000")
    assert b1.ownership_state[u0_idx, 0] == STATE_UNKNOWN
    assert np.isnan(snap1.own_t0[u0_idx, 0])
    assert snap1.n_unknown_t0[u0_idx] >= 1.0
    assert snap1.any_unknown_in_history[u0_idx] == 1.0

    # Immature supervised origin MUST raise TemporalLeakageError!
    immature_orig = 20150928  # horizon_end = 20160128 > cutoff 20151128
    b_imm = build_as_of_bundle(panel_orig, immature_orig, product_ids, policy=STRICT_PRIMARY_POLICY)
    o_imm = extract_horizon_outcomes(panel_orig, b_imm, horizon_months=4, policy=STRICT_PRIMARY_POLICY)
    ns_cfg = NegativeSamplingConfig(mode="corrected_temporal", max_positive_pairs=20, random_state=42)
    imm_pairs, _ = sample_multi_origin_corrected_temporal([(b_imm, o_imm)], ns_cfg, fit_cutoff_date=20160128)
    with pytest.raises(TemporalLeakageError):
        OwnershipHistoryGBDTRanker(max_iter=10).fit(b1, panel_orig, imm_pairs, {immature_orig: b_imm})

    # End-to-end B01 with interruption and exact resume
    plan_b01 = build_ownership_gbdt_search_plan()
    assert plan_b01["total_configs"] == 18
    mini_b01_plan = copy.deepcopy(plan_b01)
    mini_b01_plan["explicit_configurations"] = [
        {**c, "max_iter": 10, "min_samples_leaf": 5} for c in plan_b01["explicit_configurations"][:2]
    ]
    out_dir = tmp_path / "b01_run"
    ctx = _ctx(mini_lot_b_env)
    with pytest.raises(StageInterruptedForResumeTest):
        run_b01_ownership_gbdt_experiment(ctx, out_dir, search_plan_b01=mini_b01_plan, max_positive_pairs=30, interrupt_after_steps=1)
    res_b01 = run_b01_ownership_gbdt_experiment(ctx, out_dir, search_plan_b01=mini_b01_plan, max_positive_pairs=30)
    assert res_b01["summary"]["status"] == "PASS"
    assert not res_b01["outer_df"].empty
    assert not res_b01["comparisons_df"].empty


def test_b02_positive_sample_size_deduplication_and_reuse(mini_lot_b_env: dict, tmp_path: Path) -> None:
    ctx = _ctx(mini_lot_b_env)
    # 30 matches primary run max_positive_pairs -> MUST BE REUSED!
    # 10000 and None ("all") both exceed available synthetic positives -> "all" MUST BE DEDUPLICATED!
    caps = (15, 30, 10000, None)
    feas = estimate_b02_positive_sample_feasibility(ctx, caps=caps)
    assert feas["status"] == "PASS"
    assert feas["reused_from_primary_runs"] > 0
    assert feas["deduplicated_identical_dataset_skips"] > 0

    out_b02 = run_b02_positive_sample_size_sensitivity(
        ctx,
        output_dir=tmp_path / "b02_run",
        isolated_cache_dir=tmp_path / "b02_iso_cache",
        caps=caps,
    )
    df = out_b02["results_df"]
    reused_rows = df.loc[df["cap_label"] == "30"]
    assert (reused_rows["retrained"] == False).all()  # noqa: E712
    assert (reused_rows["execution_mode"] == "REUSED_FROM_PRIMARY_RUN_EXACT_PAIR_HASH_MATCH").all()
    all_rows = df.loc[df["cap_label"] == "all"]
    assert (all_rows["retrained"] == False).all()  # noqa: E712
    assert all(str(m).startswith("SKIP_DUPLICATE_IDENTICAL_DATASET_TO_") for m in all_rows["execution_mode"])


def test_b03_targeted_regeneration_k5_consistency_gate(mini_lot_b_env: dict, tmp_path: Path) -> None:
    ctx = _ctx(mini_lot_b_env)
    a04 = run_a04_top7_evaluation(ctx)
    a09 = run_a09_hprr_blend_audit(ctx)
    plan = build_b03_minimal_regeneration_plan(ctx, a04["feasibility"], a09["audit_summary"])
    # Restrict plan to 2 fast deterministic jobs (global_popularity & item_cf)
    mini_plan = {
        **plan,
        "top7_jobs": [j for j in plan["top7_jobs"] if j["family"] in ("global_popularity", "item_cf")][:2],
        "a09_jobs": [],
    }
    assert len(mini_plan["top7_jobs"]) == 2
    out_b03 = run_b03_targeted_regeneration(
        ctx,
        output_dir=tmp_path / "b03_pass",
        isolated_cache_dir=tmp_path / "b03_iso_cache",
        regeneration_plan=mini_plan,
    )
    assert out_b03["report"]["status"] == "PASS"
    assert out_b03["report"]["jobs_passed_k5_gate"] == 2
    assert not out_b03["top7_df"].empty

    # Negative test: alter saved outer_eval NPY slightly so K=5 consistency gate MUST FAIL and refuse top-7 emission!
    bad_primary = tmp_path / "bad_primary_for_b03"
    shutil.copytree(mini_lot_b_env["run_dir"], bad_primary)
    j0 = mini_plan["top7_jobs"][0]
    pattern = f"outer_eval__orig_{j0['origin_date']}__fam_{j0['family']}__*__seed_{j0['seed']}.npy"
    npy_p = list((bad_primary / ".working_arrays").glob(pattern))[0]
    arr = np.load(npy_p)
    arr[0, 2] = float(arr[0, 2] + 0.25) if arr[0, 2] < 0.5 else float(arr[0, 2] - 0.25)
    np.save(npy_p, arr)
    new_sha = sha256_file(npy_p)
    ckpt_p = bad_primary / "checkpoints" / f"{npy_p.stem}.json"
    cd = json.loads(ckpt_p.read_text(encoding="utf-8"))
    cd["result"]["per_user_metrics_sha256"] = new_sha
    ckpt_p.write_text(json.dumps(cd, indent=2) + "\n", encoding="utf-8")

    bad_ctx = _ctx(mini_lot_b_env, run_dir=bad_primary)
    one_job_plan = {**mini_plan, "top7_jobs": [j0]}
    out_fail = run_b03_targeted_regeneration(
        bad_ctx,
        output_dir=tmp_path / "b03_gate_fail",
        isolated_cache_dir=tmp_path / "b03_iso_cache_fail",
        regeneration_plan=one_job_plan,
    )
    assert out_fail["report"]["jobs_failed_k5_gate"] == 1
    assert out_fail["top7_df"].empty


def test_lot_a_interruption_resume_and_export_privacy_firewall(mini_lot_b_env: dict, tmp_path: Path) -> None:
    s02 = _load_script_module("02_enset_run_lot_a.py")
    s06 = _load_script_module("06_enset_consolidate_and_export.py")

    ctx = _ctx(mini_lot_b_env)
    lot_a_out = tmp_path / "lot_a_resumable"

    # Interrupt after 3 fresh steps, then resume to completion
    with pytest.raises(StageInterruptedForResumeTest):
        s02.run_lot_a_suite(ctx, lot_a_out, interrupt_after_steps=3)

    res = s02.run_lot_a_suite(ctx, lot_a_out)
    assert res["status"] == "PASS"
    assert res["retraining_performed"] is False
    assert len(res["steps"]) == 9

    # Consolidate & export clean LOT A directory -> PASS
    exp_dir = tmp_path / "clean_export"
    exp_res = s06.consolidate_and_build_export([lot_a_out], exp_dir)
    assert exp_res["status"] == "PASS"
    assert exp_res["privacy_audit_status"] == "PASS"
    assert Path(exp_res["export_zip"]).is_file()

    # Adversarial privacy firewall tests: reject individual CSV columns, binary NPY, and secret tokens!
    bad_stage_1 = tmp_path / "bad_privacy_csv"
    bad_stage_1.mkdir()
    pd.DataFrame({"ncodpers": ["12345"], "ndcg@5": [0.5]}).to_csv(bad_stage_1 / "leak.csv", index=False)
    aud1 = audit_export_directory(bad_stage_1)
    assert aud1["status"] == "FAIL"
    assert aud1["violations_count"] >= 1

    bad_stage_2 = tmp_path / "bad_privacy_npy"
    bad_stage_2.mkdir()
    np.save(bad_stage_2 / "scores.npy", np.zeros((2, 2)))
    aud2 = audit_export_directory(bad_stage_2)
    assert aud2["status"] == "FAIL"

    bad_stage_3 = tmp_path / "bad_privacy_secret"
    bad_stage_3.mkdir()
    fake_token = "sk-" + "1234567890abcdefghijklmnopqrstuvwxyz123456"
    atomic_write_json(bad_stage_3 / "token.json", {"note": fake_token})
    aud3 = audit_export_directory(bad_stage_3)
    assert aud3["status"] == "FAIL"


def test_lot_b_gate_locked_by_default_and_path_isolation(mini_lot_b_env: dict, tmp_path: Path) -> None:
    ctx = _ctx(mini_lot_b_env)
    a01_dir = tmp_path / "a01_for_gate"
    run_a01_integrity_audit(ctx, output_dir=a01_dir)
    a01_path = a01_dir / "ARTIFACT_INTEGRITY_REPORT.json"
    a01_sha = sha256_file(a01_path)

    out_b = tmp_path / "lot_b_out"
    cache_b = tmp_path / "lot_b_cache"

    # 1. Refused without unlock flag
    with pytest.raises(PermissionError):
        validate_lot_b_authorization(
            requested_task="B01",
            unlock_flag=False,
            authorization_path=None,
            output_dir=out_b,
            isolated_cache_dir=cache_b,
            primary_run_dir=mini_lot_b_env["run_dir"],
            primary_cache_dir=mini_lot_b_env["cache_dir"],
            lot_a_integrity_report_path=a01_path,
        )

    # 2. Refused if output_dir overlaps primary_run_opt_b!
    auth_path = tmp_path / "auth_valid.json"
    tmpl = build_lot_b_authorization_template(lot_a_integrity_report_sha256=a01_sha, authorized_tasks=["B01"])
    tmpl["approved"] = True
    tmpl["approver_name"] = "Dr. Scientific Lead"
    tmpl["approved_at_utc"] = "2026-12-02T14:00:00Z"
    atomic_write_json(auth_path, tmpl)

    with pytest.raises(PermissionError):
        validate_lot_b_authorization(
            requested_task="B01",
            unlock_flag=True,
            authorization_path=auth_path,
            output_dir=mini_lot_b_env["run_dir"] / "sub_bad",
            isolated_cache_dir=cache_b,
            primary_run_dir=mini_lot_b_env["run_dir"],
            primary_cache_dir=mini_lot_b_env["cache_dir"],
            lot_a_integrity_report_path=a01_path,
        )

    # 3. Refused for non-authorized task (B02 not in ["B01"])
    with pytest.raises(PermissionError):
        validate_lot_b_authorization(
            requested_task="B02",
            unlock_flag=True,
            authorization_path=auth_path,
            output_dir=out_b,
            isolated_cache_dir=cache_b,
            primary_run_dir=mini_lot_b_env["run_dir"],
            primary_cache_dir=mini_lot_b_env["cache_dir"],
            lot_a_integrity_report_path=a01_path,
        )

    # 4. Accepted when valid, unlocked, authorized, and isolated!
    ok = validate_lot_b_authorization(
        requested_task="B01",
        unlock_flag=True,
        authorization_path=auth_path,
        output_dir=out_b,
        isolated_cache_dir=cache_b,
        primary_run_dir=mini_lot_b_env["run_dir"],
        primary_cache_dir=mini_lot_b_env["cache_dir"],
        lot_a_integrity_report_path=a01_path,
    )
    assert ok["status"] == "AUTHORIZED"
