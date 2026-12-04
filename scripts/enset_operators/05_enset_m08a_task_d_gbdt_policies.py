#!/usr/bin/env python3
"""ENSET Script 05 (ZERO TRAINING): Task D — Diversification & policy factorial on verified Task A ownership_gbdt_14 scores."""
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
from digital_4739767_m7c.common import PrimaryRunContext
from digital_4739767_m8a.common import B01ArtifactLoader
from digital_4739767_m8a.task_d_gbdt_policies import run_task_d_gbdt_policies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 08-A Script 05 (ZERO TRAINING): Task D GBDT Policy Factorial")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--b01-run-dir", type=Path, default=None, help="Optional B01 run dir for pure-relevance K=5 reconciliation.")
    parser.add_argument("--task-a-k5-report", type=Path, required=True, help="Verified B01_K5_CONSISTENCY_REPORT.json from Script 04.")
    parser.add_argument("--private-scores-dir", type=Path, required=True, help="Isolated private score matrices dir from Script 04.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output under $BASE/mission_08_a_runs/task_d.")
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    args = parser.parse_args(argv)

    mres = verify_private_manifest(args.data_root, args.manifest)
    resolved = mres["resolved_paths"]
    products_df, product_ids = load_products_catalog(
        Path(resolved["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = (
        None
        if args.primary_cache_dir is not None
        else load_santander_panel_normalized(
            Path(resolved["banking_nba_data/santander_raw/train_ver2.csv"]),
            product_ids=product_ids,
        )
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
    b01_loader = B01ArtifactLoader(args.b01_run_dir) if args.b01_run_dir is not None else None
    protected = [args.primary_run_dir, args.primary_cache_dir, args.b01_run_dir, args.data_root]
    out = run_task_d_gbdt_policies(
        ctx,
        task_a_k5_report_path=args.task_a_k5_report,
        private_scores_dir=args.private_scores_dir,
        output_dir=args.output_dir,
        b01_loader=b01_loader,
        protected_paths=protected,
    )
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
