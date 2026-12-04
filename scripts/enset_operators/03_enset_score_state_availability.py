#!/usr/bin/env python3
"""ENSET Script 03 (Read-Only): Score and fitted-state availability report across working_arrays and persistent cache."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.pipeline_runner import (
    load_products_catalog,
    load_santander_panel_normalized,
    verify_private_manifest,
)
from digital_4739767_m7c.a04_top7_metrics import run_a04_top7_evaluation
from digital_4739767_m7c.a09_hprr_blend_audit import run_a09_hprr_blend_audit
from digital_4739767_m7c.b03_targeted_regeneration import build_b03_minimal_regeneration_plan
from digital_4739767_m7c.common import PrimaryRunContext, assert_disjoint_path, json_safe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 07-C Script 03: Read-only score & fitted-state availability report")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-cache-hashes", action="store_true")
    args = parser.parse_args(argv)

    assert_disjoint_path(args.output_dir, [args.primary_run_dir, args.primary_cache_dir, args.data_root], label="output_dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)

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

    cache_inv = ctx.cache_reader.inspect_namespaces(verify_hashes=bool(args.verify_cache_hashes))
    top7_out = run_a04_top7_evaluation(ctx, output_dir=None)
    a09_out = run_a09_hprr_blend_audit(ctx, output_dir=None)
    b03_plan = build_b03_minimal_regeneration_plan(ctx, top7_out["feasibility"], a09_out["audit_summary"])

    report = json_safe(
        {
            "status": "PASS",
            "script": "03_enset_score_state_availability",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "retraining_performed": False,
            "persistent_cache_inventory": cache_inv,
            "top7_recovery_feasibility": top7_out["feasibility"],
            "a09_hprr_blend_recovery": {
                "winner_configuration_id": a09_out["audit_summary"]["winner_configuration_id"],
                "selected_auxiliary_weight": a09_out["audit_summary"]["selected_auxiliary_weight"],
                "component_recovery_status": a09_out["audit_summary"]["component_recovery_status"],
                "recovered_pairs": a09_out["audit_summary"]["recovered_origin_seed_pairs"],
                "total_pairs": a09_out["audit_summary"]["total_origin_seed_pairs"],
                "requires_lot_b_b03": a09_out["audit_summary"]["requires_lot_b_b03"],
            },
            "minimal_b03_regeneration_plan": b03_plan,
        }
    )
    atomic_write_json(args.output_dir / "SCORE_AND_STATE_AVAILABILITY_REPORT.json", report)
    atomic_write_json(args.output_dir / "B03_MINIMAL_REGENERATION_PLAN.json", b03_plan)
    print(
        json.dumps(
            {
                "status": "PASS",
                "report": str((args.output_dir / "SCORE_AND_STATE_AVAILABILITY_REPORT.json").resolve()),
                "cache_total_entries": cache_inv["total_entries"],
                "cache_total_size_gib": cache_inv["total_size_gib"],
                "b03_total_minimal_refits_needed": b03_plan["total_minimal_refits_needed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
