#!/usr/bin/env python3
"""ENSET Script 02 (READ-ONLY, ZERO TRAINING): Task B — Ownership-History GBDT vs GRU complementary comparison."""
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
from digital_4739767_m8a.task_b_gbdt_vs_gru import run_task_b_gbdt_vs_gru


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 08-A Script 02 (READ-ONLY): Task B GBDT vs GRU")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--b01-run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output under $BASE/mission_08_a_runs/task_b.")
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
    b01_loader = B01ArtifactLoader(args.b01_run_dir)
    out = run_task_b_gbdt_vs_gru(
        ctx,
        b01_loader,
        output_dir=args.output_dir,
        protected_paths=[args.primary_run_dir, args.primary_cache_dir, args.b01_run_dir, args.data_root],
    )
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
