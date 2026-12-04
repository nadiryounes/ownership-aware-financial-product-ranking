#!/usr/bin/env python3
"""Portable adapter to prepare a local private-data manifest or synthetic demo panel.

Does NOT modify any frozen M06/M07-C/M08-A/M12-D scientific modules.
Supports two modes:
  1. --mode kaggle: builds the researcher-defined 24-product metadata catalog (`products.csv`)
     and a schema-valid `PRIVATE_DATA_INTERNAL_MANIFEST.json` referencing the user's legally
     obtained Santander Kaggle `train_ver2.csv`.
  2. --mode synthetic-demo: generates a small synthetic 24-product panel (zero Santander rows)
     and matching local manifest for end-to-end verification of manifest validation and pipelines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.constants import CANONICAL_PRODUCT_IDS
from digital_4739767_m4.pipeline_runner import generate_synthetic_panel, verify_private_manifest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(data_root: Path, train_rel: str, products_rel: str, archive_name: str) -> Path:
    members = []
    for rel in (train_rel, products_rel):
        fp = (data_root / rel).resolve()
        if not fp.is_file():
            raise FileNotFoundError(f"Expected file missing: {fp}")
        members.append({
            "source_relative_path": rel,
            "archive_path": rel,
            "size_bytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp),
        })
    manifest_path = data_root / "PRIVATE_DATA_INTERNAL_MANIFEST.json"
    payload = {
        "schema_version": "local-repro-manifest-v1",
        "archive_name": archive_name,
        "member_count": len(members),
        "members": members,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def run_kaggle_mode(train_csv: Path, data_root: Path, copy_train: bool) -> dict:
    train_src = train_csv.resolve()
    if not train_src.is_file():
        raise FileNotFoundError(f"Kaggle train_ver2.csv not found: {train_src}")
    raw_dir = data_root / "banking_nba_data" / "santander_raw"
    prep_dir = data_root / "banking_nba_data" / "santander_prepared_v2"
    raw_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    train_dst = raw_dir / "train_ver2.csv"
    if train_src != train_dst.resolve():
        if copy_train:
            shutil.copy2(train_src, train_dst)
        else:
            raise ValueError(
                f"Place train_ver2.csv at {train_dst} or pass --copy-train (symlinks are disallowed by verify_private_manifest)."
            )

    template_csv = ROOT / "configs" / "product_catalog_metadata_template.csv"
    products_dst = prep_dir / "products.csv"
    shutil.copy2(template_csv, products_dst)

    manifest_path = write_manifest(
        data_root=data_root,
        train_rel="banking_nba_data/santander_raw/train_ver2.csv",
        products_rel="banking_nba_data/santander_prepared_v2/products.csv",
        archive_name="local_user_santander_kaggle_input",
    )
    ver = verify_private_manifest(data_root, manifest_path)
    return {"mode": "kaggle", "manifest_path": str(manifest_path), "verification": ver["status"], "verified_files": ver["verified_files"]}


def run_synthetic_demo(output_dir: Path, n_users: int, seed: int) -> dict:
    output_dir = output_dir.resolve()
    raw_dir = output_dir / "banking_nba_data" / "santander_raw"
    prep_dir = output_dir / "banking_nba_data" / "santander_prepared_v2"
    raw_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    panel, products_df, _ = generate_synthetic_panel(
        n_users=int(n_users),
        n_products=len(CANONICAL_PRODUCT_IDS),
        seed=int(seed),
    )
    train_dst = raw_dir / "train_ver2.csv"
    products_dst = prep_dir / "products.csv"
    panel.to_csv(train_dst, index=False)
    products_df.to_csv(products_dst, index=False)

    manifest_path = write_manifest(
        data_root=output_dir,
        train_rel="banking_nba_data/santander_raw/train_ver2.csv",
        products_rel="banking_nba_data/santander_prepared_v2/products.csv",
        archive_name="synthetic_demo_24_products",
    )
    ver = verify_private_manifest(output_dir, manifest_path)
    return {
        "mode": "synthetic-demo",
        "data_root": str(output_dir),
        "manifest_path": str(manifest_path),
        "n_rows": int(len(panel)),
        "n_users": int(n_users),
        "verification": ver["status"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a local manifest for Kaggle Santander or synthetic demo data.")
    parser.add_argument("--mode", choices=["kaggle", "synthetic-demo"], required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Target data root directory (keep outside git repo).")
    parser.add_argument("--train-csv", type=Path, default=None, help="Path to user-obtained Kaggle train_ver2.csv (--mode kaggle).")
    parser.add_argument("--copy-train", action="store_true", help="Copy train_ver2.csv into data_root/banking_nba_data/santander_raw/.")
    parser.add_argument("--n-users", type=int, default=60, help="Number of synthetic users (--mode synthetic-demo).")
    parser.add_argument("--seed", type=int, default=20261130, help="Random seed (--mode synthetic-demo).")
    args = parser.parse_args()

    if args.mode == "kaggle":
        if args.train_csv is None:
            raise SystemExit("--train-csv is required in --mode kaggle.")
        res = run_kaggle_mode(args.train_csv, args.data_root, copy_train=args.copy_train)
    else:
        res = run_synthetic_demo(args.data_root, n_users=args.n_users, seed=args.seed)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
