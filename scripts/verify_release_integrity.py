#!/usr/bin/env python3
"""Verify release cryptographic integrity, frozen M06 digest, corrected B01 SHA-256, and clean imports."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

EXPECTED_M06_SHA256 = "7150fae9318c1de83d21318ff197ee3d30afb6c8f0c7a641ef0b6f4115c51eb6"
EXPECTED_CORRECTED_B01_SHA256 = "339b63e5c78a0ab1d7f17d8880f3a33c951b152d432da29440ccc78c6de77d31"
FORBIDDEN_HISTORICAL_B01_SHA256 = "f12be6d936fa00fd8aadef5e3039bda305bbd4cf4646507a1d82a075b92b08e0"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_all(check_manifest: bool = True) -> dict:
    from digital_4739767_m4.orchestrator import compute_pipeline_code_sha256

    m06_actual = compute_pipeline_code_sha256()
    b01_path = ROOT / "src" / "digital_4739767_m7c" / "b01_ownership_gbdt.py"
    b01_actual = sha256_file(b01_path)

    # Scan entire repo for accidental presence of forbidden historical buggy B01 file
    forbidden_hits = []
    for p in ROOT.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        if sha256_file(p) == FORBIDDEN_HISTORICAL_B01_SHA256:
            forbidden_hits.append(p.relative_to(ROOT).as_posix())

    # Verify clean imports of all public packages
    imported = {}
    for mod in (
        "digital_4739767_m4",
        "digital_4739767_m4.pipeline_runner",
        "digital_4739767_m7c",
        "digital_4739767_m7c.b01_ownership_gbdt",
        "digital_4739767_m8a",
        "digital_4739767_m8a.task_a_b01_top7",
        "digital_4739767_m8a.task_b_gbdt_vs_gru",
        "digital_4739767_m8a.task_d_gbdt_policies",
        "digital_4739767_m12d",
        "digital_4739767_m12d.b01_corrected_pipeline",
        "digital_4739767_m02",
        "digital_4739767_m02.metrics_vectorized",
        "digital_4739767_m02.metrics_independent",
        "digital_4739767_m02.paired_inference",
    ):
        importlib.import_module(mod)
        imported[mod] = "OK"

    manifest_ok = 0
    manifest_fail = []
    mf = ROOT / "SHA256SUMS.txt"
    if check_manifest and not mf.is_file():
        manifest_fail.append("SHA256SUMS.txt missing")
    if check_manifest and mf.is_file():
        for line in mf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected_h, rel = line.strip().split(None, 1)
            fp = ROOT / rel
            if fp.is_file() and sha256_file(fp) == expected_h:
                manifest_ok += 1
            else:
                manifest_fail.append(rel)

    passed = (
        m06_actual == EXPECTED_M06_SHA256
        and b01_actual == EXPECTED_CORRECTED_B01_SHA256
        and len(forbidden_hits) == 0
        and len(manifest_fail) == 0
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "frozen_m06_code_sha256": m06_actual,
        "frozen_m06_matches": m06_actual == EXPECTED_M06_SHA256,
        "corrected_b01_sha256": b01_actual,
        "corrected_b01_matches": b01_actual == EXPECTED_CORRECTED_B01_SHA256,
        "forbidden_historical_b01_hits": forbidden_hits,
        "imports_verified": len(imported),
        "manifest_files_ok": manifest_ok,
        "manifest_failures": manifest_fail,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify M14 release candidate integrity and hashes.")
    parser.add_argument("--skip-manifest", action="store_true", help="Skip SHA256SUMS.txt check.")
    args = parser.parse_args()
    res = verify_all(check_manifest=not args.skip_manifest)
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
