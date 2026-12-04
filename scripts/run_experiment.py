#!/usr/bin/env python3
"""Config-driven scientific experiment launcher for DIGITAL-4739767 (Mission 04E final hardened).

Residual fixes wired in CLI:
- M04D-01: Loads Santander train_ver2.csv and products.csv EXCLUSIVELY from verified
  manifest resolved_paths (supports PRIVATE_DATA_INTERNAL_MANIFEST.json).
- M04D-02: Enforces structured consolidated Mission 05 acceptance receipt gate.
- M04D-03: Builds full immutable RunConfig fingerprint including search_plan content SHA-256,
  hardware/solvers/backends/GRU/policy/seeds/code SHA-256/dependency versions.
- M04D-04: Reports explicit technical_status and scientific_status.
- M04D-05: Configurable --ablation-seed-mode and --policy-seed-mode (primary_3_seeds vs exploratory_single_seed).
- M04D-06: Consistent Option C --gru-min-history-months (default 2) shared across validation and outer.
- M04D-07: Configurable --max-memory-mib (default 'auto' detecting cgroup/RAM instead of hardcoded 8192).
- M04D-08: Integrated --run-negative-sampling-comparisons arm.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.constants import (
    OUTER_HORIZON_MONTHS as HORIZON_MONTHS,
    OUTER_ORIGINS_PREREGISTERED as OUTER_ORIGINS,
    VALIDATION_ORIGIN_PREREGISTERED as VALIDATION_ORIGIN,
)
from digital_4739767_m4.orchestrator import ExperimentOrchestrator, detect_system_memory_limits
from digital_4739767_m4.pipeline_runner import (
    ALL_MODEL_FAMILIES,
    PipelineInterruptedForResumeTest,
    RuntimeHardwarePolicy,
    ScientificPipelineRunner,
    build_immutable_run_config,
    generate_synthetic_panel,
    load_products_catalog,
    load_santander_panel_normalized,
    mature_training_origins_for_cutoff,
    validate_search_plan_wiring,
    verify_private_manifest,
)
from digital_4739767_m4.temporal_panel import continuous_month_calendar


def _parse_max_memory(val: str) -> int | None:
    if val is None or str(val).strip().lower() in ("auto", "none", "0", ""):
        return None
    n = int(val)
    if n <= 0:
        raise ValueError("--max-memory-mib must be a positive integer or 'auto'.")
    return n


def _trim_search_plan_for_synthetic(
    base_plan: dict,
    max_configs_per_family: int,
    gru_max_epochs: int,
    fit_seeds: list[int],
    outer_cutoffs: list[str],
) -> dict:
    plan = copy.deepcopy(base_plan)
    for fam, cfgs in plan["explicit_configurations"].items():
        subset = cfgs[:max_configs_per_family]
        if fam == "sequential_gru":
            for c in subset:
                c["max_epochs"] = int(gru_max_epochs)
                c["batch_size"] = min(int(c["batch_size"]), 64)
        elif fam == "gradient_boosting":
            for c in subset:
                c["max_iter"] = min(int(c["max_iter"]), 20)
        plan["explicit_configurations"][fam] = subset
    plan["fit_seeds"] = list(fit_seeds)
    plan["outer_cutoffs"] = list(outer_cutoffs)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="DIGITAL-4739767 Mission 04E Experiment Runner")
    parser.add_argument(
        "--mode",
        choices=["dry-run", "smoke-synthetic", "end-to-end-synthetic", "scientific-training"],
        default="dry-run",
    )
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results" / "experiment_run")
    parser.add_argument("--run-id", type=str, default="m04e_experiment")
    parser.add_argument(
        "--max-memory-mib",
        type=str,
        default="auto",
        help="Explicit hard RSS cap in MiB, or 'auto' (85%% of detected host/cgroup RAM).",
    )
    parser.add_argument("--min-free-disk-gib", type=float, default=1.0)
    parser.add_argument("--max-cached-bundles", type=int, default=4)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--unlock-scientific-training", action="store_true")
    parser.add_argument("--mission05-receipt", type=Path, default=None)
    parser.add_argument("--als-solver", choices=["reference_cpu", "batched_cpu", "batched_cuda"], default="batched_cpu")
    parser.add_argument(
        "--neighbor-backend",
        choices=["sklearn_historical", "blocked_revised_cpu", "blocked_revised_cuda"],
        default="blocked_revised_cpu",
    )
    parser.add_argument(
        "--gbdt-backend",
        choices=["hist_gbdt", "xgboost_cpu", "xgboost_gpu", "lightgbm_cpu", "lightgbm_gpu"],
        default="hist_gbdt",
    )
    parser.add_argument("--gru-backend", choices=["auto", "pytorch", "numpy_reference"], default="auto")
    parser.add_argument("--gru-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--gru-min-history-months", type=int, default=2)
    parser.add_argument(
        "--ablation-seed-mode",
        choices=["primary_3_seeds", "exploratory_single_seed"],
        default="primary_3_seeds",
    )
    parser.add_argument(
        "--policy-seed-mode",
        choices=["primary_3_seeds", "exploratory_single_seed"],
        default="primary_3_seeds",
    )
    parser.add_argument("--run-negative-sampling-comparisons", action="store_true")
    parser.add_argument("--interrupt-after-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261130)
    # Mission 06-OPT operational flags
    parser.add_argument("--cache-dir", type=Path, default=None, help="Private ENSET persistent scientific cache directory.")
    parser.add_argument("--cache-max-gib", type=float, default=40.0, help="Disk quota (GiB) for persistent scientific cache.")
    parser.add_argument("--disable-persistent-cache", action="store_true")
    parser.add_argument("--neighbor-query-block", type=int, default=None)
    parser.add_argument("--neighbor-ref-block", type=int, default=None)
    parser.add_argument("--feature-chunk-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1, help="Bounded worker concurrency for independent configs.")
    parser.add_argument("--threads-per-worker", type=int, default=12, help="BLAS/OpenMP threads per worker.")
    parser.add_argument("--cpu-budget", type=int, default=30, help="Total vCPU budget preventing oversubscription.")
    parser.add_argument("--gpu-ids", type=str, default="", help="Single GPU ID for NVIDIA A10 execution (e.g. '0'; multi-GPU not wired in 06-OPT-B).")
    parser.add_argument(
        "--tie-break-policy",
        choices=["validated_m04_fit_seconds", "deterministic_proposed_v2"],
        default="validated_m04_fit_seconds",
        help="Validation tie-break rule (default preserves validated M04 protocol; deterministic_proposed_v2 requires explicit scientific approval).",
    )
    parser.add_argument(
        "--approve-tie-break-amendment",
        action="store_true",
        help="Explicit scientific-lead authorization required for --tie-break-policy deterministic_proposed_v2 in scientific-training mode (OPT-A08).",
    )
    parser.add_argument("--progress", action="store_true", help="Emit real-time progress lines to stderr.")
    args = parser.parse_args()

    max_mem_mib = _parse_max_memory(args.max_memory_mib)
    gpu_ids = tuple(int(x.strip()) for x in args.gpu_ids.split(",") if x.strip())
    if len(gpu_ids) > 1:
        raise ValueError(
            f"Mission 06-OPT-B supports single-GPU NVIDIA A10 execution only (received --gpu-ids={args.gpu_ids!r}; OPT-A05)."
        )
    if (
        args.mode == "scientific-training"
        and args.tie_break_policy == "deterministic_proposed_v2"
        and not args.approve_tie_break_amendment
    ):
        raise RuntimeError(
            "Using --tie-break-policy deterministic_proposed_v2 in scientific-training mode requires explicit "
            "scientific-lead approval via --approve-tie-break-amendment (OPT-A08)."
        )
    search_plan = json.loads(args.search_plan.read_text())

    if args.mode == "dry-run":
        wiring = validate_search_plan_wiring(search_plan)
        cal = list(continuous_month_calendar(20150128, 20160528))
        schedule = {
            "validation_origin": VALIDATION_ORIGIN,
            "mature_origins_for_validation": mature_training_origins_for_cutoff(cal, VALIDATION_ORIGIN, HORIZON_MONTHS),
            "outer_origins": list(OUTER_ORIGINS),
            "mature_origins_for_outer": {
                str(o): mature_training_origins_for_cutoff(cal, o, HORIZON_MONTHS) for o in OUTER_ORIGINS
            },
        }
        payload = {
            "status": "PASS",
            "scientific_status": "NOT_EXECUTED",
            "mode": "dry-run",
            "search_plan": str(args.search_plan),
            "wiring_validation": wiring,
            "temporal_schedule": schedule,
            "detected_memory_limits": detect_system_memory_limits(),
            "gru_primary_min_history_months": int(args.gru_min_history_months),
            "ablation_seed_mode": args.ablation_seed_mode,
            "policy_seed_mode": args.policy_seed_mode,
            "tie_break_policy": args.tie_break_policy,
            "persistent_cache_enabled": not bool(args.disable_persistent_cache),
            "parallel_workers": int(args.workers),
            "threads_per_worker": int(args.threads_per_worker),
            "gpu_ids": list(gpu_ids),
            "scientific_training_locked": True,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.mode in ("smoke-synthetic", "end-to-end-synthetic"):
        is_e2e = args.mode == "end-to-end-synthetic"
        n_users = 200 if is_e2e else 110
        n_products = 12 if is_e2e else 10
        panel_df, products_df, product_ids = generate_synthetic_panel(
            n_users=n_users, n_products=n_products, seed=args.seed
        )
        plan_eff = _trim_search_plan_for_synthetic(
            search_plan,
            max_configs_per_family=2 if is_e2e else 1,
            gru_max_epochs=3 if is_e2e else 2,
            fit_seeds=[42, 123, 2026] if is_e2e else [42, 123],
            outer_cutoffs=["2015-11-28", "2015-12-28", "2016-01-28"] if is_e2e else ["2015-11-28", "2015-12-28"],
        )
        ab_mode = args.ablation_seed_mode if is_e2e else "exploratory_single_seed"
        pol_mode = args.policy_seed_mode if is_e2e else "exploratory_single_seed"
        run_ns = bool(args.run_negative_sampling_comparisons or is_e2e)
        runtime = RuntimeHardwarePolicy(
            als_solver_mode=args.als_solver,
            neighbor_backend=args.neighbor_backend,
            gbdt_backend=args.gbdt_backend,
            gru_backend=args.gru_backend,
            gru_device=args.gru_device,
            gru_min_history_months=int(args.gru_min_history_months),
            gru_sensitivity_min_history_months=(3,) if is_e2e else (),
            ablation_seed_mode=ab_mode,
            policy_seed_mode=pol_mode,
            max_cached_bundles=int(args.max_cached_bundles),
            max_positive_pairs=3000 if is_e2e else 1200,
            bootstrap_replications=150 if is_e2e else 80,
            permutation_replications=300 if is_e2e else 150,
            p3_max_users=180 if is_e2e else 100,
            enforce_scalar_oracle_check=True,
            tie_break_policy=args.tie_break_policy,
            enable_persistent_cache=not bool(args.disable_persistent_cache),
            persistent_cache_dir=str(args.cache_dir) if args.cache_dir else None,
            persistent_cache_max_disk_gib=float(args.cache_max_gib),
            neighbor_query_block=args.neighbor_query_block,
            neighbor_ref_block=args.neighbor_ref_block,
            feature_chunk_size=args.feature_chunk_size,
            parallel_workers=int(args.workers),
            threads_per_worker=int(args.threads_per_worker),
            cpu_budget=int(args.cpu_budget),
            gpu_ids=gpu_ids,
            emit_terminal_progress=bool(args.progress),
        )
        rc = build_immutable_run_config(
            run_id=args.run_id,
            stage=args.mode,
            mode="synthetic_smoke",
            seed=args.seed,
            search_plan=plan_eff,
            runtime=runtime,
            families=ALL_MODEL_FAMILIES,
            run_ablations=True,
            run_policies=True,
            run_statistics=True,
            run_negative_sampling_comparisons=run_ns,
            max_memory_mib=max_mem_mib,
            min_free_disk_gib=args.min_free_disk_gib,
            extra_parameters={"n_users": n_users, "n_products": n_products, "mode": args.mode},
        )
        runner = ScientificPipelineRunner(
            run_dir=args.run_dir,
            run_config=rc,
            search_plan=plan_eff,
            panel_df=panel_df,
            products_df=products_df,
            product_ids=product_ids,
            runtime=runtime,
            families=ALL_MODEL_FAMILIES,
            run_ablations=True,
            run_policies=True,
            run_statistics=True,
            run_negative_sampling_comparisons=run_ns,
            interrupt_after_steps=args.interrupt_after_steps,
        )
        try:
            out = runner.run()
        except PipelineInterruptedForResumeTest as exc:
            print(json.dumps({"status": "INTERRUPTED", "reason": str(exc)}, indent=2))
            return 2
        print(
            json.dumps(
                {
                    "status": out["status"],
                    "scientific_status": out["scientific_status"],
                    "technical_status": out["technical_status"],
                    "mode": args.mode,
                    "export_path": out["export_path"],
                    "validation_winners": out["summary"]["validation_winners"],
                    "cache_telemetry": out["summary"]["cache_telemetry"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if out["status"] == "PASS" else 1

    # Real Santander scientific-training mode (STRICTLY GATED by consolidated Mission 05 receipt)
    runtime = RuntimeHardwarePolicy(
        als_solver_mode=args.als_solver,
        neighbor_backend=args.neighbor_backend,
        gbdt_backend=args.gbdt_backend,
        gru_backend=args.gru_backend,
        gru_device=args.gru_device,
        gru_min_history_months=int(args.gru_min_history_months),
        gru_sensitivity_min_history_months=(3,),
        ablation_seed_mode=args.ablation_seed_mode,
        policy_seed_mode=args.policy_seed_mode,
        max_cached_bundles=int(args.max_cached_bundles),
        tie_break_policy=args.tie_break_policy,
        enable_persistent_cache=not bool(args.disable_persistent_cache),
        persistent_cache_dir=str(args.cache_dir) if args.cache_dir else None,
        persistent_cache_max_disk_gib=float(args.cache_max_gib),
        neighbor_query_block=args.neighbor_query_block,
        neighbor_ref_block=args.neighbor_ref_block,
        feature_chunk_size=args.feature_chunk_size,
        parallel_workers=int(args.workers),
        threads_per_worker=int(args.threads_per_worker),
        cpu_budget=int(args.cpu_budget),
        gpu_ids=gpu_ids,
        emit_terminal_progress=bool(args.progress),
    )
    # Fail closed BEFORE reading any Santander files!
    prelim_rc = build_immutable_run_config(
        run_id=args.run_id,
        stage="scientific_training_santander",
        mode="scientific_training",
        seed=args.seed,
        search_plan=search_plan,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_statistics=True,
        run_negative_sampling_comparisons=True,
        max_memory_mib=max_mem_mib,
        min_free_disk_gib=max(args.min_free_disk_gib, 10.0),
        allow_scientific_training=bool(args.unlock_scientific_training),
        enset_mission_05_receipt_path=str(args.mission05_receipt) if args.mission05_receipt else None,
    )
    orch_check = ExperimentOrchestrator(args.run_dir, prelim_rc)
    orch_check._check_scientific_training_gate()
    orch_check.check_preflight_resources()

    if args.data_root is None or args.manifest is None:
        raise ValueError("scientific-training requires both --data-root and --manifest.")

    # M04D-01: Verify private manifest strictly and load ONLY the verified resolved_paths!
    manifest_res = verify_private_manifest(args.data_root, args.manifest)
    products_csv = Path(manifest_res["resolved_paths"]["banking_nba_data/santander_prepared_v2/products.csv"])
    train_csv = Path(manifest_res["resolved_paths"]["banking_nba_data/santander_raw/train_ver2.csv"])

    # M04D-03: Bind verified data file digests directly into immutable RunConfig
    rc = build_immutable_run_config(
        run_id=args.run_id,
        stage="scientific_training_santander",
        mode="scientific_training",
        seed=args.seed,
        search_plan=search_plan,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_statistics=True,
        run_negative_sampling_comparisons=True,
        max_memory_mib=max_mem_mib,
        min_free_disk_gib=max(args.min_free_disk_gib, 10.0),
        expected_input_hashes=manifest_res["digests"],
        allow_scientific_training=bool(args.unlock_scientific_training),
        enset_mission_05_receipt_path=str(args.mission05_receipt),
        extra_parameters={"manifest_sha256": manifest_res["manifest_sha256"]},
    )

    products_df, product_ids = load_products_catalog(products_csv)
    panel_df = load_santander_panel_normalized(train_csv, product_ids=product_ids)

    runner = ScientificPipelineRunner(
        run_dir=args.run_dir,
        run_config=rc,
        search_plan=search_plan,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        runtime=runtime,
        families=ALL_MODEL_FAMILIES,
        run_ablations=True,
        run_policies=True,
        run_statistics=True,
        run_negative_sampling_comparisons=True,
        interrupt_after_steps=args.interrupt_after_steps,
    )
    out = runner.run()
    print(
        json.dumps(
            {
                "status": out["status"],
                "scientific_status": out["scientific_status"],
                "export_path": out["export_path"],
            },
            indent=2,
        )
    )
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
