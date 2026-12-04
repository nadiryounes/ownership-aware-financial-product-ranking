#!/usr/bin/env python3
"""ENSET Script 01 (Read-Only): Inventory, SHA-256 verification, and cohort/row alignment audit (A01)."""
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
from digital_4739767_m7c.a01_integrity import run_a01_integrity_audit
from digital_4739767_m7c.common import PrimaryRunContext, assert_disjoint_path


def load_context_from_args(args: argparse.Namespace, *, load_panel: bool = True) -> PrimaryRunContext:
    products_df = None
    product_ids = None
    panel_df = None

    if getattr(args, "data_root", None) is not None and getattr(args, "manifest", None) is not None:
        mres = verify_private_manifest(args.data_root, args.manifest)
        products_csv = Path(mres["resolved_paths"]["banking_nba_data/santander_prepared_v2/products.csv"])
        products_df, product_ids = load_products_catalog(products_csv)
        if load_panel:
            train_csv = Path(mres["resolved_paths"]["banking_nba_data/santander_raw/train_ver2.csv"])
            panel_df = load_santander_panel_normalized(train_csv, product_ids=product_ids)

    search_plan = (
        json.loads(args.search_plan.read_text(encoding="utf-8"))
        if getattr(args, "search_plan", None) and args.search_plan.is_file()
        else None
    )
    return PrimaryRunContext(
        primary_run_dir=args.primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=args.primary_cache_dir,
        search_plan=search_plan,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 07-C Script 01: Read-only inventory & integrity (A01)")
    parser.add_argument("--primary-run-dir", type=Path, required=True, help="Read-only path to primary_run_opt_b.")
    parser.add_argument("--primary-cache-dir", type=Path, default=None, help="Read-only path to private_scientific_cache_opt_b.")
    parser.add_argument("--data-root", type=Path, default=None, help="Read-only path to private_data.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to PRIVATE_DATA_INTERNAL_MANIFEST.json.")
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="New isolated output dir under $BASE/mission_07_c_runs/.")
    parser.add_argument("--strict-enset", action="store_true", help="Enforce exact 462/225/SHA-256 ENSET primary run expectations.")
    parser.add_argument("--verify-cache-hashes", action="store_true", help="Verify SHA-256 of every entry in private cache (read-only).")
    parser.add_argument("--skip-panel-load-if-cached", action="store_true", help="Avoid loading train_ver2.csv if bundles/outcomes are in cache.")
    args = parser.parse_args(argv)

    assert_disjoint_path(args.output_dir, [args.primary_run_dir, args.primary_cache_dir, args.data_root], label="output_dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_context_from_args(args, load_panel=not bool(args.skip_panel_load_if_cached))
    report = run_a01_integrity_audit(
        ctx,
        output_dir=args.output_dir,
        strict_enset_expectations=bool(args.strict_enset),
        verify_cache_hashes=bool(args.verify_cache_hashes),
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_report": str((args.output_dir / "ARTIFACT_INTEGRITY_REPORT.json").resolve()),
                "checkpoints_total": report["checkpoints"]["total_files"],
                "working_arrays_valid_sha": report["working_arrays"]["valid_sha256_count"],
                "all_artifacts_alignment_proven": report["working_arrays"]["all_artifacts_alignment_proven"],
                "errors_count": len(report["errors"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
