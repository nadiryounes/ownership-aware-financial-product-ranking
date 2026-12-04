#!/usr/bin/env python3
"""ENSET Script 03 (READ-ONLY, ZERO TRAINING): Task C — Historical 10,000-user cohort snapshot recency audit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.pipeline_runner import verify_private_manifest
from digital_4739767_m8a.task_c_historical_recency import run_task_c_historical_profile_recency


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 08-A Script 03 (READ-ONLY): Task C Historical Recency")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Isolated output under $BASE/mission_08_a_runs/task_c.")
    parser.add_argument("--primary-run-dir", type=Path, default=None)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args(argv)

    mres = verify_private_manifest(args.data_root, args.manifest)
    resolved = mres["resolved_paths"]

    p_metrics = resolved.get(
        "results/ijecs_final_corrected/canonical/santander_hprr_pure_relevance_seed42/per_user_metrics_nba.csv"
    )
    p_profiles = resolved.get("banking_nba_data/santander_prepared_v2/profiles.csv")
    p_raw = resolved.get("banking_nba_data/santander_raw/train_ver2.csv")

    out = run_task_c_historical_profile_recency(
        per_user_metrics_path=Path(p_metrics) if p_metrics else None,
        profiles_path=Path(p_profiles) if p_profiles else None,
        raw_panel_path=Path(p_raw) if p_raw else None,
        output_dir=args.output_dir,
        protected_paths=[args.data_root, args.primary_run_dir, args.primary_cache_dir],
        chunksize=args.chunksize,
    )
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
