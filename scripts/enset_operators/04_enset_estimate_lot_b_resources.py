#!/usr/bin/env python3
"""ENSET Script 04 (Read-Only): Resource, memory, disk, and sample-size feasibility estimator for LOT B (B01, B02, B03)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.orchestrator import atomic_write_json, collect_resource_snapshot, sha256_file
from digital_4739767_m4.pipeline_runner import (
    load_products_catalog,
    load_santander_panel_normalized,
    verify_private_manifest,
)
from digital_4739767_m7c.b01_ownership_gbdt import build_ownership_gbdt_search_plan
from digital_4739767_m7c.b02_positive_sample_size import estimate_b02_positive_sample_feasibility
from digital_4739767_m7c.common import PrimaryRunContext, assert_disjoint_path, json_safe
from digital_4739767_m7c.lot_b_gate import build_lot_b_authorization_template


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 07-C Script 04: Read-only LOT B resource feasibility estimator")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lot-a-dir", type=Path, default=None, help="Completed LOT A output directory (for A01 SHA-256 & B03 plan).")
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--output-dir", type=Path, required=True)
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

    b02_feas = estimate_b02_positive_sample_feasibility(
        ctx, output_path=args.output_dir / "POSITIVE_SAMPLE_SIZE_FEASIBILITY.json"
    )
    b01_plan = build_ownership_gbdt_search_plan()

    # Estimate B01 footprint (~147 float32 features x 250k supervised rows at 50k positives 4:1 ~= 140 MiB per matrix)
    n_b01_features = 13 + 4 * len(product_ids) + 33 + 5
    b01_rows_est = 50000 * 5
    b01_train_matrix_mib = round((b01_rows_est * n_b01_features * 4) / (1024 ** 2), 2)
    b01_estimate = {
        "n_validation_configs": int(b01_plan["total_configs"]),
        "n_outer_fits": len(ctx.outer_origins) * len(ctx.fit_seeds),
        "total_model_fits": int(b01_plan["total_configs"]) + len(ctx.outer_origins) * len(ctx.fit_seeds),
        "feature_count": int(n_b01_features),
        "estimated_dense_train_matrix_mib": b01_train_matrix_mib,
        "estimated_peak_ram_gib": round(max(4.0, b01_train_matrix_mib * 8.0 / 1024.0), 2),
        "estimated_disk_gib": 0.5,
        "requires_gpu": False,
        "backend": "sklearn.ensemble.HistGradientBoostingClassifier (CPU)",
    }

    b03_summary = {"plan_found": False, "total_minimal_refits_needed": None}
    a01_sha = "0" * 64
    if args.lot_a_dir is not None:
        a01_path = args.lot_a_dir / "ARTIFACT_INTEGRITY_REPORT.json"
        if a01_path.is_file():
            a01_sha = sha256_file(a01_path)
        b03_path = args.lot_a_dir / "B03_MINIMAL_REGENERATION_PLAN.json"
        if b03_path.is_file():
            b03_data = json.loads(b03_path.read_text(encoding="utf-8"))
            b03_summary = {
                "plan_found": True,
                "top7_missing_runs_count": b03_data.get("top7_missing_runs_count"),
                "a09_missing_runs_count": b03_data.get("a09_missing_runs_count"),
                "total_minimal_refits_needed": b03_data.get("total_minimal_refits_needed"),
            }

    host_snap = collect_resource_snapshot(args.output_dir)
    estimate_report = json_safe(
        {
            "status": "PASS",
            "script": "04_enset_estimate_lot_b_resources",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "training_executed": False,
            "lot_b_remains_locked": True,
            "host_resources": host_snap,
            "b01_ownership_gbdt_estimate": b01_estimate,
            "b02_positive_sample_size_estimate": {
                "reused_from_primary_runs": b02_feas["reused_from_primary_runs"],
                "deduplicated_skips": b02_feas["deduplicated_identical_dataset_skips"],
                "minimal_fresh_fits_needed": b02_feas["minimal_fresh_fits_needed"],
                "peak_estimated_feature_frame_ram_mib": b02_feas["peak_estimated_feature_frame_ram_mib"],
                "memory_feasible": b02_feas["memory_feasible_on_current_host"],
                "disk_feasible": b02_feas["disk_feasible_on_current_host"],
            },
            "b03_targeted_regeneration_estimate": b03_summary,
        }
    )

    atomic_write_json(args.output_dir / "LOT_B_RESOURCE_ESTIMATE.json", estimate_report)
    template = build_lot_b_authorization_template(lot_a_integrity_report_sha256=a01_sha)
    atomic_write_json(args.output_dir / "LOT_B_AUTHORIZATION_TEMPLATE.json", template)
    print(json.dumps(estimate_report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
