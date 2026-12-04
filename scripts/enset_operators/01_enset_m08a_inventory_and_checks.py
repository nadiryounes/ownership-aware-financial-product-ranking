#!/usr/bin/env python3
"""ENSET Script 01 (READ-ONLY): Mission 08-A inventory, B01/primary integrity check, cat_vocab check, and authorization template."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.orchestrator import atomic_write_json, compute_pipeline_code_sha256, sha256_file
from digital_4739767_m4.pipeline_runner import (
    load_products_catalog,
    load_santander_panel_normalized,
    verify_private_manifest,
)
from digital_4739767_m7c.common import (
    EXPECTED_M06_CODE_SHA256,
    PrimaryRunContext,
    assert_disjoint_path,
    json_safe,
)
from digital_4739767_m8a.common import (
    B01ArtifactLoader,
    build_m08a_authorization_template,
)
from digital_4739767_m8a.task_a_b01_top7 import inspect_cat_vocab_across_cutoffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 08-A Script 01 (READ-ONLY): Inventory & authorization template")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--b01-run-dir", type=Path, required=True, help="Completed Mission 07-C B01 output directory.")
    parser.add_argument("--m07c-a04-top7-csv", type=Path, default=None, help="Mission 07-C A04 TOP7_METRICS.csv.")
    parser.add_argument("--m07c-b03-top7-csv", type=Path, default=None, help="Optional Mission 07-C B03 TOP7 CSV.")
    parser.add_argument("--existing-b01-scores-dir", type=Path, default=None, help="Optional dir with existing B01 scores.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output under $BASE/mission_08_a_runs/inventory.")
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--check-cat-vocab", action="store_true", help="Also verify OwnershipHistorySnapshot cat_vocab parity across cutoffs.")
    args = parser.parse_args(argv)

    protected = [args.primary_run_dir, args.primary_cache_dir, args.b01_run_dir, args.data_root]
    assert_disjoint_path(args.output_dir, protected, label="m08a_inventory_output_dir")

    code_sha = compute_pipeline_code_sha256()
    if code_sha != EXPECTED_M06_CODE_SHA256:
        raise RuntimeError(f"Frozen 0.6.1-opt-b code SHA-256 mismatch: {code_sha} != {EXPECTED_M06_CODE_SHA256}")

    mres = verify_private_manifest(args.data_root, args.manifest)
    resolved = mres["resolved_paths"]
    products_df, product_ids = load_products_catalog(
        Path(resolved["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = (
        load_santander_panel_normalized(
            Path(resolved["banking_nba_data/santander_raw/train_ver2.csv"]),
            product_ids=product_ids,
        )
        if args.check_cat_vocab or args.primary_cache_dir is None
        else None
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

    b01_loader = B01ArtifactLoader(args.b01_run_dir, existing_scores_dir=args.existing_b01_scores_dir)
    b01_audit = b01_loader.audit_all_outer_artifacts(ctx)
    vocab_audit = inspect_cat_vocab_across_cutoffs(ctx) if panel_df is not None else {"checked": False, "reason": "skipped_use_--check-cat-vocab"}

    # Check historical cohort sources for Task C
    hist_keys = {
        "per_user_metrics_nba": "results/ijecs_final_corrected/canonical/santander_hprr_pure_relevance_seed42/per_user_metrics_nba.csv",
        "prepared_profiles": "banking_nba_data/santander_prepared_v2/profiles.csv",
        "raw_panel": "banking_nba_data/santander_raw/train_ver2.csv",
    }
    task_c_sources = {
        k: {
            "in_manifest": rel in resolved,
            "exists": bool(rel in resolved and Path(resolved[rel]).is_file()),
        }
        for k, rel in hist_keys.items()
    }

    report = json_safe(
        {
            "status": "PASS",
            "mission": "08-A",
            "script": "01_enset_m08a_inventory_and_checks",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frozen_m06_code_sha256": code_sha,
            "primary_run_checkpoints_count": len(ctx.load_all_checkpoints()),
            "b01_audit": b01_audit,
            "cat_vocab_audit": vocab_audit,
            "m07c_a04_top7_csv_present": bool(args.m07c_a04_top7_csv and args.m07c_a04_top7_csv.is_file()),
            "m07c_b03_top7_csv_present": bool(args.m07c_b03_top7_csv and args.m07c_b03_top7_csv.is_file()),
            "task_c_historical_sources": task_c_sources,
            "task_c_recoverable_inputs_present": all(v["exists"] for v in task_c_sources.values()),
            "read_only_guarantee": True,
        }
    )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    inv_path = out_dir / "M08A_INVENTORY_REPORT.json"
    atomic_write_json(inv_path, report)
    inv_sha = sha256_file(inv_path)

    auth_tpl = build_m08a_authorization_template(
        inventory_report_sha256=inv_sha,
        refits_needed=int(b01_audit["refits_needed"]),
    )
    atomic_write_json(out_dir / "M08A_AUTHORIZATION_TEMPLATE.json", auth_tpl)

    print(
        json.dumps(
            {
                "status": "PASS",
                "inventory_report": str(inv_path),
                "inventory_report_sha256": inv_sha,
                "refits_needed": b01_audit["refits_needed"],
                "recommended_snapshot_cache_mode": b01_audit["snapshot_cache_detection"]["recommended_snapshot_cache_mode"],
                "task_c_recoverable_inputs_present": report["task_c_recoverable_inputs_present"],
                "authorization_template": str(out_dir / "M08A_AUTHORIZATION_TEMPLATE.json"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
