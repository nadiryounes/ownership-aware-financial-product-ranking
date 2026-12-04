#!/usr/bin/env python3
"""ENSET Script 03: Privacy-audited aggregate consolidation and safe export archive builder (zero recursive deletion)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.orchestrator import atomic_write_json, sha256_file
from digital_4739767_m7c.common import (
    FORBIDDEN_EXPORT_SUFFIXES,
    assert_disjoint_path,
    atomic_write_text,
    audit_export_directory,
)
from digital_4739767_m8a.common import M08A_FORBIDDEN_EXPORT_TOKENS

ALLOWED_EXPORT_EXTENSIONS = (".json", ".csv", ".md", ".txt")
SKIP_INTERNAL_DIR_PREFIXES = (
    ".m08a_checkpoints",
    ".m07c_checkpoints",
    ".working_arrays",
    ".cache",
    ".private_scientific_cache",
    "private_scores_do_not_export",
)


def consolidate_and_build_m12d_export(
    source_dirs: list[Path],
    export_dir: Path,
    *,
    protected_paths: list[Path | None] | None = None,
    zip_name: str = "DIGITAL_4739767_MISSION_12E2_ENSET_EXPORT.zip",
) -> dict:
    out = Path(export_dir).resolve()
    # Export directory must be disjoint from protected historical paths AND from every source directory (prevents self-recursion).
    assert_disjoint_path(out, list(protected_paths or []) + [Path(s).resolve() for s in source_dirs], label="m12e_export_dir")
    staging = out / "aggregate_export_staging"
    if staging.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing export staging directory '{staging}' (no recursive deletion). "
            "Specify a fresh --export-dir."
        )
    staging.mkdir(parents=True, exist_ok=False)

    copied: list[str] = []
    skipped: list[dict[str, str]] = []

    for src_root in source_dirs:
        sr = Path(src_root).resolve()
        if not sr.is_dir():
            continue
        bucket = sr.name
        for p in sorted(sr.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(sr)
            rel_posix = rel.as_posix()
            if any(part.startswith(SKIP_INTERNAL_DIR_PREFIXES) for part in rel.parts):
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": "internal_checkpoint_or_private_dir"})
                continue
            if p.name.startswith(".") or p.name.endswith(".log"):
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": "hidden_or_local_log_file"})
                continue
            if any(tok in rel_posix for tok in M08A_FORBIDDEN_EXPORT_TOKENS):
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": "forbidden_private_token"})
                continue
            if any(p.name.lower().endswith(suf) for suf in FORBIDDEN_EXPORT_SUFFIXES):
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": "forbidden_binary_suffix"})
                continue
            if p.suffix.lower() not in ALLOWED_EXPORT_EXTENSIONS:
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": f"non_aggregate_extension:{p.suffix}"})
                continue

            dest = staging / bucket / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            copied.append((Path(bucket) / rel).as_posix())

    privacy_audit = audit_export_directory(staging)
    if privacy_audit["status"] != "PASS":
        atomic_write_json(out / "EXPORT_PRIVACY_AUDIT_FAILED.json", privacy_audit)
        raise PermissionError(
            f"Mission 12-E export blocked by privacy firewall ({privacy_audit['violations_count']} violations): "
            f"{privacy_audit['violations'][:5]}"
        )

    checklist_md = "\n".join(
        [
            "# Manual Export Review Checklist (Mission 12-E2 Corrected B01)",
            "",
            f"- Verified UTC: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
            f"- Aggregate files audited: {privacy_audit['files_checked']}",
            f"- Automated privacy violations: {privacy_audit['violations_count']}",
            "",
            "Confirm manually before transferring out of ENSET:",
            "",
            "- [ ] Zero raw Santander files, customer IDs (`ncodpers`, `customer_id`), or raw category dictionaries.",
            "- [ ] Zero binary matrices (`.npy`, `.pkl`, `.pt`, `private_scores_do_not_export/`, `.working_arrays_b01/`).",
            "- [ ] `M12D_REPRODUCIBILITY_AND_INTEGRITY_REPORT.json` reports `status = PASS`, `cumulative_fit_attempts_started_all_invocations <= 9`, `task_d_total_eligibility_violations = 0`, `task_a_all_fits_single_vocab_verified = true`.",
            "- [ ] Historical Mission 06 / 07-C / 08-A / 12-C directories remained read-only and unmodified.",
            "- [ ] `EXPORT_PRIVACY_AUDIT.json` reports `status = PASS` and `violations_count = 0`.",
        ]
    ) + "\n"
    atomic_write_text(staging / "MANUAL_EXPORT_REVIEW_CHECKLIST.md", checklist_md)
    atomic_write_json(staging / "EXPORT_PRIVACY_AUDIT.json", privacy_audit)

    final_files = sorted(p for p in staging.rglob("*") if p.is_file())
    sums_lines = [f"{sha256_file(p)}  {p.relative_to(staging).as_posix()}" for p in final_files]
    atomic_write_text(staging / "EXPORT_SHA256SUMS.txt", "\n".join(sums_lines) + "\n")

    zip_path = out / zip_name
    if zip_path.exists():
        raise FileExistsError(f"Export archive already exists: {zip_path}")
    all_pack = sorted(p for p in staging.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in all_pack:
            zf.write(p, arcname=f"mission_12_e2_enset_export/{p.relative_to(staging).as_posix()}")

    zip_sha = sha256_file(zip_path)
    atomic_write_text(out / f"{zip_name}.sha256", f"{zip_sha}  {zip_name}\n")

    return {
        "status": "PASS",
        "privacy_audit_status": privacy_audit["status"],
        "files_exported": len(all_pack),
        "files_skipped_private_or_internal": len(skipped),
        "export_zip": str(zip_path),
        "export_zip_sha256": zip_sha,
        "manual_review_required_before_transfer": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 12-E Script 03: Privacy-audited aggregate export")
    parser.add_argument("--source-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--primary-run-dir", type=Path, default=None)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--original-b01-run-dir", type=Path, default=None)
    parser.add_argument("--original-m08a-runs-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    res = consolidate_and_build_m12d_export(
        args.source_dirs,
        args.export_dir,
        protected_paths=[
            args.primary_run_dir,
            args.primary_cache_dir,
            args.original_b01_run_dir,
            args.original_m08a_runs_dir,
        ],
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
