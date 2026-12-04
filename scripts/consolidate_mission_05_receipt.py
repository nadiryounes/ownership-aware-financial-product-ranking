#!/usr/bin/env python3
"""Consolidate verified Mission 05 ENSET outputs into a structured acceptance receipt (M04D-02).

Intended exclusively for ENSET Mission 05 execution AFTER:
1. Isolated Linux GPU environment verification (verify_enset_environment.py --kind gpu) passes,
2. Full pytest suite passes on ENSET,
3. Dry-run and end-to-end synthetic smoke run pass on ENSET,
4. Representative ENSET benchmarks (large_cpu + representative_enset with --with-cuda) pass,
5. Human PI explicitly provides approval (--approver-name and --confirm-human-authorization).

NEVER run locally to fabricate a Mission 05 receipt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4 import __version__ as PACKAGE_VERSION
from digital_4739767_m4.orchestrator import (
    compute_pipeline_code_sha256,
    sha256_file,
    validate_mission_05_receipt,
)
from digital_4739767_m4.pipeline_runner import compute_search_plan_sha256


def consolidate_receipt(
    *,
    env_gpu_json: Path,
    pytest_json: Path,
    smoke_dry_run_json: Path,
    smoke_e2e_json: Path,
    benchmarks_json: Path,
    search_plan_json: Path,
    protocol_yaml: Path,
    approver_name: str,
    confirm_human_authorization: bool,
) -> dict:
    if not confirm_human_authorization or not str(approver_name).strip():
        raise PermissionError("Explicit --confirm-human-authorization and non-empty --approver-name are required.")

    env_d = json.loads(env_gpu_json.read_text())
    pyt_d = json.loads(pytest_json.read_text())
    dry_d = json.loads(smoke_dry_run_json.read_text())
    e2e_d = json.loads(smoke_e2e_json.read_text())
    ben_d = json.loads(benchmarks_json.read_text())
    sp_d = json.loads(search_plan_json.read_text())

    receipt = {
        "receipt_type": "mission_05_consolidated_acceptance",
        "mission_id": "05",
        "consolidated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_status": "PASS",
        "pipeline_identity": {
            "version": PACKAGE_VERSION,
            "pipeline_sha256": compute_pipeline_code_sha256(),
        },
        "validated_config": {
            "search_plan_sha256": compute_search_plan_sha256(sp_d),
            "protocol_sha256": sha256_file(protocol_yaml),
        },
        "environment_validation": {
            "status": env_d.get("status"),
            "kind": env_d.get("kind"),
            "platform": env_d.get("platform"),
            "python": env_d.get("python"),
            "hardware": env_d.get("hardware"),
        },
        "cuda_validation": {
            "status": env_d.get("cuda", {}).get("status"),
            "cuda_equivalence": env_d.get("cuda_equivalence"),
            "device": env_d.get("cuda", {}).get("device"),
            "neighbors_max_abs_diff": env_d.get("cuda", {}).get("neighbors_max_abs_diff"),
            "als_score_max_abs_diff": env_d.get("cuda", {}).get("als_score_max_abs_diff"),
        },
        "mandatory_tests": {
            "status": pyt_d.get("status"),
            "passed": pyt_d.get("total_tests_passed", 0),
            "failed": pyt_d.get("total_tests_failed", -1),
        },
        "smoke_tests": {
            "status": "PASS" if (dry_d.get("status") == "PASS" and e2e_d.get("status") == "PASS") else "FAIL",
            "dry_run": dry_d.get("status"),
            "synthetic_e2e": e2e_d.get("status"),
        },
        "benchmarks_validation": {
            "status": "PASS" if ben_d.get("cuda_executed") is True and {"large_cpu", "representative_enset"}.issubset(set(ben_d.get("runs", {}).keys())) else "FAIL",
            "scales_completed": sorted(ben_d.get("runs", {}).keys()),
            "cuda_executed": bool(ben_d.get("cuda_executed")),
        },
        "human_authorization": {
            "approved": True,
            "approver_name": str(approver_name).strip(),
            "approved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "approval_scope": "mission_06_santander_scientific_training",
        },
    }
    # Validate strictly against the exact gate validator before emitting!
    validate_mission_05_receipt(
        receipt,
        expected_pipeline_version=PACKAGE_VERSION,
        expected_pipeline_sha256=compute_pipeline_code_sha256(),
        expected_search_plan_sha256=compute_search_plan_sha256(sp_d),
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidate Mission 05 ENSET acceptance receipt")
    parser.add_argument("--env-gpu-json", type=Path, required=True)
    parser.add_argument("--pytest-json", type=Path, required=True)
    parser.add_argument("--smoke-dry-run-json", type=Path, required=True)
    parser.add_argument("--smoke-e2e-json", type=Path, required=True)
    parser.add_argument("--benchmarks-json", type=Path, required=True)
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--protocol-yaml", type=Path, default=ROOT / "configs/protocol_v2.yaml")
    parser.add_argument("--approver-name", type=str, required=True)
    parser.add_argument("--confirm-human-authorization", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    receipt = consolidate_receipt(
        env_gpu_json=args.env_gpu_json,
        pytest_json=args.pytest_json,
        smoke_dry_run_json=args.smoke_dry_run_json,
        smoke_e2e_json=args.smoke_e2e_json,
        benchmarks_json=args.benchmarks_json,
        search_plan_json=args.search_plan,
        protocol_yaml=args.protocol_yaml,
        approver_name=args.approver_name,
        confirm_human_authorization=args.confirm_human_authorization,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "PASS", "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
