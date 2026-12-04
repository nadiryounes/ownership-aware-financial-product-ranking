#!/usr/bin/env python3
"""ENSET Script 04 (LOCKED BY DEFAULT): Task A — Recover or refit ownership_gbdt_14 (<=9 fits), enforce K=5 <=1e-12, compute K=7 + 9-model benchmark."""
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
from digital_4739767_m7c.common import PrimaryRunContext, StageInterruptedForResumeTest
from digital_4739767_m8a.common import (
    K5_CONSISTENCY_TOL,
    MAX_B01_REFITS,
    B01ArtifactLoader,
    validate_m08a_refit_authorization,
)
from digital_4739767_m8a.task_a_b01_top7 import run_task_a_b01_top7


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 08-A Script 04 (LOCKED): Task A B01 K=7 & 9-model benchmark")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--b01-run-dir", type=Path, required=True)
    parser.add_argument("--m07c-a04-top7-csv", type=Path, default=None)
    parser.add_argument("--m07c-b03-top7-csv", type=Path, default=None)
    parser.add_argument("--existing-b01-scores-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output under $BASE/mission_08_a_runs/task_a.")
    parser.add_argument("--private-scores-dir", type=Path, required=True, help="Isolated private dir (chmod 700, never exported).")
    parser.add_argument("--inventory-report", type=Path, required=True, help="Verified M08A_INVENTORY_REPORT.json from Script 01.")
    parser.add_argument("--unlock-b01-refit", action="store_true", help="Explicitly unlock <=9 refits of ownership_gbdt_14.")
    parser.add_argument("--authorization-json", type=Path, default=None, help="Signed human authorization JSON receipt.")
    parser.add_argument("--snapshot-cache-mode", choices=["auto", "continuous_from_val", "outer_only"], default="auto")
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--interrupt-after-steps", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    protected = [args.primary_run_dir, args.primary_cache_dir, args.b01_run_dir, args.data_root]
    b01_loader = B01ArtifactLoader(args.b01_run_dir, existing_scores_dir=args.existing_b01_scores_dir)

    # Fail closed BEFORE reading any Santander data if refit is requested or scores absent!
    auth_receipt = validate_m08a_refit_authorization(
        unlock_flag=bool(args.unlock_b01_refit),
        authorization_path=args.authorization_json,
        output_dir=args.output_dir,
        private_scores_dir=args.private_scores_dir,
        protected_paths=protected,
        inventory_report_path=args.inventory_report,
        requested_max_fits=MAX_B01_REFITS,
    )

    mres = verify_private_manifest(args.data_root, args.manifest)
    resolved = mres["resolved_paths"]
    products_df, product_ids = load_products_catalog(
        Path(resolved["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = load_santander_panel_normalized(
        Path(resolved["banking_nba_data/santander_raw/train_ver2.csv"]),
        product_ids=product_ids,
    )
    search_plan = json.loads(args.search_plan.read_text(encoding="utf-8")) if args.search_plan.is_file() else None
    ctx = PrimaryRunContext(
        primary_run_dir=args.primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=args.primary_cache_dir,
        search_plan=search_plan,
    )

    try:
        out = run_task_a_b01_top7(
            ctx,
            b01_loader,
            output_dir=args.output_dir,
            private_scores_dir=args.private_scores_dir,
            protected_paths=protected,
            m07c_a04_top7_csv=args.m07c_a04_top7_csv,
            m07c_b03_top7_csv=args.m07c_b03_top7_csv,
            snapshot_cache_mode=args.snapshot_cache_mode,
            k5_tol=K5_CONSISTENCY_TOL,
            max_allowed_fits=int(auth_receipt["max_allowed_fits"]),
            allow_refit=True,
            interrupt_after_steps=args.interrupt_after_steps,
            emit_terminal_progress=bool(args.progress),
        )
    except StageInterruptedForResumeTest as exc:
        print(json.dumps({"status": "INTERRUPTED", "task": "TaskA", "reason": str(exc)}, indent=2))
        return 2

    print(
        json.dumps(
            {
                "authorization": auth_receipt,
                "k5_report_status": out["k5_report"]["status"],
                "max_k5_per_user_abs_diff": out["k5_report"]["max_k5_per_user_abs_diff"],
                "max_k7_scalar_oracle_abs_diff": out["k5_report"]["max_k7_scalar_oracle_abs_diff"],
                "complete_top7_benchmark_families": out["k5_report"]["complete_top7_benchmark_families"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
