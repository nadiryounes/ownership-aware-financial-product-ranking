#!/usr/bin/env python3
"""ENSET Script 05 (LOCKED BY DEFAULT): Targeted LOT B experiments (B01, B02, B03) with isolated output & cache."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.pipeline_runner import (
    load_products_catalog,
    load_santander_panel_normalized,
    verify_private_manifest,
)
from digital_4739767_m7c.b01_ownership_gbdt import run_b01_ownership_gbdt_experiment
from digital_4739767_m7c.b02_positive_sample_size import run_b02_positive_sample_size_sensitivity
from digital_4739767_m7c.b03_targeted_regeneration import run_b03_targeted_regeneration
from digital_4739767_m7c.common import PrimaryRunContext, StageInterruptedForResumeTest
from digital_4739767_m7c.lot_b_gate import validate_lot_b_authorization


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 07-C Script 05 (LOCKED): Targeted LOT B runner")
    parser.add_argument("--task", choices=["B01", "B02", "B03"], required=True)
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None, help="Read-only reference to existing cache.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output under $BASE/mission_07_c_runs/.")
    parser.add_argument("--isolated-cache-dir", type=Path, required=True, help="Isolated writable cache for LOT B only.")
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--b01-search-plan", type=Path, default=ROOT / "OWNERSHIP_GBDT_SEARCH_PLAN.json")
    parser.add_argument("--b03-plan-json", type=Path, default=None, help="Required for --task B03.")
    parser.add_argument("--lot-a-integrity-report", type=Path, required=True, help="Verified LOT A ARTIFACT_INTEGRITY_REPORT.json.")
    parser.add_argument("--unlock-lot-b-training", action="store_true", help="Explicitly unlock real Santander LOT B training.")
    parser.add_argument("--lot-b-authorization", type=Path, default=None, help="Signed JSON authorization file.")
    parser.add_argument("--gpu-ids", type=str, default="0", help="Single GPU ID only (default '0').")
    parser.add_argument("--interrupt-after-steps", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    gpu_ids = [x.strip() for x in args.gpu_ids.split(",") if x.strip()]
    if len(gpu_ids) > 1:
        raise ValueError(f"Mission 07-C supports single-GPU execution only (received --gpu-ids={args.gpu_ids!r}).")

    # Fail closed BEFORE reading any Santander data!
    auth_receipt = validate_lot_b_authorization(
        requested_task=args.task,
        unlock_flag=bool(args.unlock_lot_b_training),
        authorization_path=args.lot_b_authorization,
        output_dir=args.output_dir,
        isolated_cache_dir=args.isolated_cache_dir,
        primary_run_dir=args.primary_run_dir,
        primary_cache_dir=args.primary_cache_dir,
        lot_a_integrity_report_path=args.lot_a_integrity_report,
    )

    mres = verify_private_manifest(args.data_root, args.manifest)
    products_df, product_ids = load_products_catalog(
        Path(mres["resolved_paths"]["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = load_santander_panel_normalized(
        Path(mres["resolved_paths"]["banking_nba_data/santander_raw/train_ver2.csv"]),
        product_ids=product_ids,
    )
    search_plan = json.loads(args.search_plan.read_text(encoding="utf-8"))
    ctx = PrimaryRunContext(
        primary_run_dir=args.primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=args.primary_cache_dir,
        search_plan=search_plan,
    )
    protected = [args.primary_run_dir, args.primary_cache_dir, args.data_root]

    try:
        if args.task == "B01":
            plan_b01 = json.loads(args.b01_search_plan.read_text(encoding="utf-8")) if args.b01_search_plan.is_file() else None
            out = run_b01_ownership_gbdt_experiment(
                ctx,
                args.output_dir,
                search_plan_b01=plan_b01,
                protected_paths=protected,
                interrupt_after_steps=args.interrupt_after_steps,
                emit_terminal_progress=bool(args.progress),
            )
            payload = {"authorization": auth_receipt, "result": out["summary"]}
        elif args.task == "B02":
            out = run_b02_positive_sample_size_sensitivity(
                ctx,
                args.output_dir,
                args.isolated_cache_dir,
                protected_paths=protected,
                interrupt_after_steps=args.interrupt_after_steps,
                emit_terminal_progress=bool(args.progress),
            )
            payload = {"authorization": auth_receipt, "result": {"rows": len(out["results_df"]), "status": "PASS"}}
        else:
            if args.b03_plan_json is None or not args.b03_plan_json.is_file():
                raise FileNotFoundError("Task B03 requires --b03-plan-json from Script 03.")
            b03_plan = json.loads(args.b03_plan_json.read_text(encoding="utf-8"))
            out = run_b03_targeted_regeneration(
                ctx,
                args.output_dir,
                args.isolated_cache_dir,
                b03_plan,
                protected_paths=protected,
                interrupt_after_steps=args.interrupt_after_steps,
                emit_terminal_progress=bool(args.progress),
            )
            payload = {"authorization": auth_receipt, "result": out["report"]}
    except StageInterruptedForResumeTest as exc:
        print(json.dumps({"status": "INTERRUPTED", "task": args.task, "reason": str(exc)}, indent=2))
        return 2

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
