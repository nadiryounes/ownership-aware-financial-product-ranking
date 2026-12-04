#!/usr/bin/env python3
"""ENSET Script 01 (READ-ONLY, 0 fits): Step-01 preflight, validation invariance check, 9/9 pair parity."""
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
from digital_4739767_m12d.b01_corrected_pipeline import run_m12d_preflight_checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mission 12-E1 Script 01 (READ-ONLY, 0 fits): Preliminary preflight and 20150728 validation invariance"
    )
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--original-b01-run-dir", type=Path, required=True)
    parser.add_argument("--m07c-a04-top7-csv", type=Path, default=None)
    parser.add_argument("--m07c-b03-top7-csv", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh isolated preflight run directory.")
    args = parser.parse_args(argv)

    protected = [args.primary_run_dir, args.primary_cache_dir, args.original_b01_run_dir, args.data_root, ROOT]
    mres = verify_private_manifest(args.data_root, args.manifest)
    resolved = mres["resolved_paths"]
    products_df, product_ids = load_products_catalog(
        Path(resolved["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = load_santander_panel_normalized(
        Path(resolved["banking_nba_data/santander_raw/train_ver2.csv"]),
        product_ids=product_ids,
    )
    ctx = PrimaryRunContext(
        primary_run_dir=args.primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=args.primary_cache_dir,
    )
    orig_b01_loader = B01ArtifactLoader(args.original_b01_run_dir)
    out = run_m12d_preflight_checks(
        ctx,
        orig_b01_loader,
        code_root=ROOT,
        output_dir=args.output_dir,
        protected_paths=protected,
        m07c_a04_top7_csv=args.m07c_a04_top7_csv,
        m07c_b03_top7_csv=args.m07c_b03_top7_csv,
    )
    rep = out["report"]
    print(
        json.dumps(
            {
                "status": rep["status"],
                "model_fit_calls_executed": rep["model_fit_calls_executed"],
                "sklearn_version": rep["sklearn_version"],
                "frozen_m06_code_verified": rep["frozen_m06_code_verified"],
                "corrected_b01_code_verified": rep["corrected_b01_code_verified"],
                "validation_invariance_verified": rep["validation_20150728_invariance"]["validation_invariance_verified"],
                "all_9_outer_pair_hashes_match_original_b01": rep["all_9_outer_pair_hashes_match_original_b01"],
                "all_9_outer_fits_single_vocab_consistent": rep["all_9_outer_fits_single_vocab_consistent"],
                "preflight_report_sha256": out["report_sha256"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
