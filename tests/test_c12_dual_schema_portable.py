"""Portable C12 dual-schema cache verifier & security tests (synthetic only, zero external ZIP dependencies)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
SCRIPT04_PATH = REPO_ROOT / "scripts" / "enset_operators" / "04_enset_m12e1_complete_preflight.py"


def _load_script04():
    from digital_4739767_m7c.b01_ownership_gbdt import OwnershipHistoryGBDTRanker

    orig_fit = OwnershipHistoryGBDTRanker.fit
    try:
        spec = importlib.util.spec_from_file_location("m14_script04_preflight", SCRIPT04_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        OwnershipHistoryGBDTRanker.fit = orig_fit


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _create_standard_entry(cache_dir: Path, ns: str, key: str, arr: np.ndarray) -> tuple[Path, Path]:
    shard_dir = cache_dir / ns / "ab"
    shard_dir.mkdir(parents=True, exist_ok=True)
    payload = shard_dir / f"{key}.npy"
    np.save(payload, arr)
    meta = shard_dir / f"{key}.meta.json"
    meta.write_text(
        json.dumps({
            "namespace": ns,
            "key": key,
            "payload_filename": payload.name,
            "payload_sha256": _sha256(payload),
            "size_bytes": payload.stat().st_size,
        }),
        encoding="utf-8",
    )
    return meta, payload


def _create_qblock_entry(cache_dir: Path, block_dir_name: str, block_idx: int, arr: np.ndarray) -> tuple[Path, Path]:
    bdir = cache_dir / "neighbor_blocks" / block_dir_name
    bdir.mkdir(parents=True, exist_ok=True)
    stem = f"qblock_{block_idx:06d}"
    payload = bdir / f"{stem}.npz"
    np.savez(payload, data=arr)
    meta = bdir / f"{stem}.meta.json"
    meta.write_text(
        json.dumps({
            "signature": "synthetic_sig_v1",
            "block_idx": int(block_idx),
            "sha256": _sha256(payload),
        }),
        encoding="utf-8",
    )
    return meta, payload


def test_c12_dual_schema_valid_standard_and_intermediate_blocks(tmp_path: Path) -> None:
    mod = _load_script04()
    cache = tmp_path / "cache"
    _create_standard_entry(cache, "bundles", "b_20151128", np.arange(8, dtype=np.float32))
    _create_standard_entry(cache, "outcomes", "o_20151128", np.arange(4, dtype=np.float32))
    _create_qblock_entry(cache, "blocks_abcd1234", 0, np.ones((4, 3), dtype=np.float64))
    _create_qblock_entry(cache, "blocks_abcd1234", 1, np.zeros((4, 3), dtype=np.float64))

    res = mod.verify_persistent_cache_dual_schema(cache)
    assert res["total_real_corruptions_or_errors"] == 0
    assert res["standard_entries_valid"] == 2
    assert res["intermediate_blocks_valid"] == 2
    assert res["total_json_files_verified"] == 4


def test_c12_detects_real_corruption_in_intermediate_block(tmp_path: Path) -> None:
    mod = _load_script04()
    cache = tmp_path / "cache_corrupt_blk"
    _create_standard_entry(cache, "bundles", "b_20151128", np.arange(8, dtype=np.float32))
    _, payload = _create_qblock_entry(cache, "blocks_abcd1234", 0, np.ones((4, 3), dtype=np.float64))
    payload.write_bytes(payload.read_bytes() + b"corrupt")

    res = mod.verify_persistent_cache_dual_schema(cache)
    assert res["intermediate_corrupt_hashes"] == 1
    assert res["total_real_corruptions_or_errors"] >= 1


def test_c12_detects_missing_payload_and_unknown_json(tmp_path: Path) -> None:
    mod = _load_script04()
    cache = tmp_path / "cache_missing"
    _, payload = _create_qblock_entry(cache, "blocks_abcd1234", 0, np.ones((2, 2), dtype=np.float64))
    payload.unlink()
    (cache / "unexpected.json").write_text('{"x": 1}', encoding="utf-8")

    res = mod.verify_persistent_cache_dual_schema(cache)
    assert res["missing_payload_files"] == 1
    assert res["unexpected_json_files"] == 1
    assert res["total_real_corruptions_or_errors"] == 2


def test_c12_detects_standard_entry_corruption(tmp_path: Path) -> None:
    mod = _load_script04()
    cache = tmp_path / "cache_corrupt_std"
    _, payload = _create_standard_entry(cache, "bundles", "b_20151128", np.arange(8, dtype=np.float32))
    payload.write_bytes(payload.read_bytes() + b"x")

    res = mod.verify_persistent_cache_dual_schema(cache)
    assert res["standard_corrupt_hashes"] == 1
    assert res["total_real_corruptions_or_errors"] == 1
