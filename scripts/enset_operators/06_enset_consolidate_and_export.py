#!/usr/bin/env python3
"""ENSET Script 06: Privacy-audited consolidation and safe aggregate export builder (Sections 18-19)."""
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
    FORBIDDEN_EXPORT_PATH_TOKENS,
    FORBIDDEN_EXPORT_SUFFIXES,
    assert_disjoint_path,
    atomic_write_text,
    audit_export_directory,
)

ALLOWED_EXPORT_EXTENSIONS = (".json", ".csv", ".md", ".txt")
SKIP_INTERNAL_DIR_PREFIXES = (".m07c_checkpoints", ".working_arrays", ".cache", ".private_scientific_cache")


def consolidate_and_build_export(
    source_dirs: list[Path],
    export_dir: Path,
    *,
    protected_paths: list[Path | None] | None = None,
    zip_name: str = "DIGITAL_4739767_MISSION_07_C_ENSET_EXPORT.zip",
) -> dict:
    out = Path(export_dir).resolve()
    assert_disjoint_path(out, protected_paths or [], label="export_dir")
    staging = out / "aggregate_export_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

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
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": "internal_checkpoint_or_working_dir"})
                continue
            if p.name.startswith("."):
                skipped.append({"source": f"{bucket}/{rel_posix}", "reason": "hidden_runtime_file"})
                continue
            if any(tok in rel_posix for tok in FORBIDDEN_EXPORT_PATH_TOKENS):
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

    # Automated privacy audit across ALL staged files (fail-closed!)
    privacy_audit = audit_export_directory(staging)
    if privacy_audit["status"] != "PASS":
        atomic_write_json(out / "EXPORT_PRIVACY_AUDIT_FAILED.json", privacy_audit)
        raise PermissionError(
            f"Export blocked by automated privacy firewall ({privacy_audit['violations_count']} violations): "
            f"{privacy_audit['violations'][:5]}"
        )

    checklist_md = "\n".join(
        [
            "# Liste de revue manuelle avant transfert hors d'ENSET (Mission 07-C)",
            "",
            f"- Horodatage UTC : {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
            f"- Fichiers agrégés audités : {privacy_audit['files_checked']}",
            f"- Violations automatisées détectées : {privacy_audit['violations_count']}",
            "",
            "Avant tout transfert vers ChatGPT ou hors d'ENSET, confirmer manuellement :",
            "",
            "- [ ] Aucun fichier `train_ver2.csv`, `ncodpers`, `customer_id`, identifiant utilisateur ou profil individuel.",
            "- [ ] Aucune matrice `.npy`, `.npz`, `.pkl`, `.pt`, matrice de scores individuels, métrique individuelle ou facteur latent.",
            "- [ ] Aucun cache privé (`private_scientific_cache_opt_b`, `.cache_lot_b`, `.working_arrays`).",
            "- [ ] Toutes les tables CSV contiennent uniquement des métriques, distributions ou tests statistiques agrégés.",
            "- [ ] `EXPORT_PRIVACY_AUDIT.json` affiche `status = PASS` et `violations_count = 0`.",
        ]
    ) + "\n"
    atomic_write_text(staging / "MANUAL_EXPORT_REVIEW_CHECKLIST.md", checklist_md)
    atomic_write_json(staging / "EXPORT_PRIVACY_AUDIT.json", privacy_audit)

    # Re-hash final staged files and write EXPORT_SHA256SUMS.txt
    final_files = sorted(p for p in staging.rglob("*") if p.is_file())
    sums_lines = [f"{sha256_file(p)}  {p.relative_to(staging).as_posix()}" for p in final_files]
    atomic_write_text(staging / "EXPORT_SHA256SUMS.txt", "\n".join(sums_lines) + "\n")

    zip_path = out / zip_name
    if zip_path.exists():
        zip_path.unlink()
    all_pack = sorted(p for p in staging.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in all_pack:
            zf.write(p, arcname=f"mission_07_c_enset_export/{p.relative_to(staging).as_posix()}")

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
    parser = argparse.ArgumentParser(description="Mission 07-C Script 06: Privacy-audited consolidation & export")
    parser.add_argument("--source-dirs", type=Path, nargs="+", required=True, help="Completed mission_07_c_runs subdirs.")
    parser.add_argument("--export-dir", type=Path, required=True, help="Output dir for privacy-audited export.")
    parser.add_argument("--primary-run-dir", type=Path, default=None)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    res = consolidate_and_build_export(
        args.source_dirs,
        args.export_dir,
        protected_paths=[args.primary_run_dir, args.primary_cache_dir],
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
