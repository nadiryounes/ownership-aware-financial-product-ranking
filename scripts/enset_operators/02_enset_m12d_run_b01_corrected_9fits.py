#!/usr/bin/env python3
"""ENSET Script 02 (LOCKED BY DEFAULT — DUAL-GATE): Mission 12-E2 controlled <=9 cumulative fit execution."""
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
from digital_4739767_m7c.common import EXPECTED_M06_CODE_SHA256, PrimaryRunContext, StageInterruptedForResumeTest
from digital_4739767_m8a.common import MAX_B01_REFITS, B01ArtifactLoader
from digital_4739767_m12d import EXPECTED_CORRECTED_B01_SHA256
from digital_4739767_m12d.b01_corrected_pipeline import (
    run_m12d_corrected_b01_pipeline,
    validate_m12d_refit_authorization,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mission 12-E2 Script 02 (DUAL-GATE LOCKED): <=9 cumulative fits of corrected ownership_gbdt_14"
    )
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--original-b01-run-dir", type=Path, required=True, help="Read-only archived M07-C B01 run dir.")
    parser.add_argument("--original-m08a-runs-dir", type=Path, default=None, help="Optional read-only archived M08-A runs dir.")
    parser.add_argument("--m07c-a04-top7-csv", type=Path, default=None)
    parser.add_argument("--m07c-b03-top7-csv", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output directory.")
    parser.add_argument("--private-scores-dir", type=Path, required=True, help="Isolated chmod 700 private score dir.")
    parser.add_argument("--preflight-report", type=Path, required=True, help="Verified M12D_PREFLIGHT_REPORT.json (PASS).")
    parser.add_argument(
        "--complete-verdict",
        type=Path,
        required=True,
        help="Verified M12E1_COMPLETE_PREFLIGHT_VERDICT.json (PASS, 14/14 mandatory checks). Required simultaneously with --preflight-report.",
    )
    parser.add_argument("--unlock-b01-corrected-refit", action="store_true", help="Explicitly unlock <=9 cumulative fits.")
    parser.add_argument("--authorization-json", type=Path, default=None, help="Signed human M12-E2 authorization receipt.")
    parser.add_argument("--interrupt-after-steps", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    protected = [
        args.primary_run_dir,
        args.primary_cache_dir,
        args.original_b01_run_dir,
        args.original_m08a_runs_dir,
        args.data_root,
        ROOT,
    ]

    # Fail closed BEFORE reading any Santander data if dual-gate preflight PASS + human signature is missing!
    auth_receipt = validate_m12d_refit_authorization(
        unlock_flag=bool(args.unlock_b01_corrected_refit),
        authorization_path=args.authorization_json,
        output_dir=args.output_dir,
        private_scores_dir=args.private_scores_dir,
        protected_paths=protected,
        preflight_report_path=args.preflight_report,
        complete_verdict_path=args.complete_verdict,
        code_root=ROOT,
        expected_corrected_b01_sha256=EXPECTED_CORRECTED_B01_SHA256,
        expected_m06_code_sha256=EXPECTED_M06_CODE_SHA256,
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
    ctx = PrimaryRunContext(
        primary_run_dir=args.primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=args.primary_cache_dir,
    )
    orig_b01_loader = B01ArtifactLoader(args.original_b01_run_dir)

    try:
        out = run_m12d_corrected_b01_pipeline(
            ctx,
            output_dir=args.output_dir,
            private_scores_dir=args.private_scores_dir,
            authorization_receipt=auth_receipt,
            original_b01_loader=orig_b01_loader,
            protected_paths=protected,
            m07c_a04_top7_csv=args.m07c_a04_top7_csv,
            m07c_b03_top7_csv=args.m07c_b03_top7_csv,
            max_allowed_fits=int(auth_receipt["max_allowed_fits"]),
            interrupt_after_steps=args.interrupt_after_steps,
            emit_terminal_progress=bool(args.progress),
        )
    except StageInterruptedForResumeTest as exc:
        print(json.dumps({"status": "INTERRUPTED", "mission": "12-E2", "reason": str(exc)}, indent=2))
        return 2

    print(
        json.dumps(
            {
                "authorization": auth_receipt,
                "master_report": out["master_report"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
