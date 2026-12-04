#!/usr/bin/env python3
"""ENSET Script 04 (READ-ONLY, 0 Santander fits): Autonomous 14-point Mission 12-E1-D final preflight verifier.

Implements all Mission 12-E1 controls with the Mission 12-E1-D dual-schema strict C12 cache verifier,
without modifying historical artifacts or the frozen M06/B01 scientific code:
- Hard runtime guard blocking any call to OwnershipHistoryGBDTRanker.fit() on Santander.
- Fresh output directory enforcement (refuses to overwrite existing preflight verdicts).
- Exact uniqueness and schema/family identity verification of M07-C Top-7 CSVs.
- Bit-for-bit vs numeric comparison (dtype, shape, IEEE-754 raw bit pattern, signed zeros, NaN mask, max_abs_diff).
- Independent reference categorical encoder (pure pandas/NumPy directly from bundle.profiles; never calls OwnershipHistorySnapshot).
- All 142 non-profile-categorical features verified bit-for-bit across all 9 outer (cutoff, seed) training pair sets.
- Exact cell-level comparison of historical candidates (eligible_candidates) and targets (corrected_targets) against
  M06 cached bundles/outcomes, aggregate cohort_and_censoring diagnostics, and M06 HPRR score-to-K5 evaluation replay.
- Deep cryptographic SHA-256 pre/post snapshot comparison across historical M06, M07-C B01, M08-A, Top-7, manifest, and cache,
  distinguishing standard cache entries (`payload_filename` + `payload_sha256`) from native intermediate `blocks_*` checkpoints
  (`sha256` on `.npz`/`.pkl`) and failing closed on any missing, unreadable, unknown-schema, or corrupted file.
- Dual-gate lock self-verification (proving Step-01 report alone can never unlock M12-E2).
- Fail-closed privacy firewall + M12E2_AUTHORIZATION_TEMPLATE.json emitted ONLY when verdict == PASS (14/14).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.cohorts import describe_p3_followup_slices
from digital_4739767_m4.constants import CATEGORICAL_PROFILE_COLS, STATE_OWNED
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
    validate_supervised_inputs,
)
from digital_4739767_m4.orchestrator import (
    atomic_write_json,
    compute_pipeline_code_sha256,
    scan_export_payload_for_privacy,
    sha256_file,
)
from digital_4739767_m4.persistent_cache import PersistentScientificCache
from digital_4739767_m4.pipeline_runner import (
    load_products_catalog,
    load_santander_panel_normalized,
    mature_training_origins_for_cutoff,
    verify_private_manifest,
)
from digital_4739767_m4.temporal_panel import (
    AsOfBundle,
    add_months_yyyymmdd,
    build_as_of_bundle,
    extract_horizon_outcomes,
)
from digital_4739767_m7c.a01_integrity import run_a01_integrity_audit
from digital_4739767_m7c.b01_ownership_gbdt import (
    HIST_GBDT_MAX_BINS,
    OwnershipHistoryGBDTRanker,
    OwnershipHistorySnapshot,
)
from digital_4739767_m7c.common import (
    EXPECTED_M06_AGGREGATE_SHA256,
    EXPECTED_M06_CHECKPOINT_COUNT,
    EXPECTED_M06_CODE_SHA256,
    EXPECTED_M06_NPY_COUNT,
    EXPECTED_M06_VERSION,
    PrimaryRunContext,
    assert_disjoint_path,
    atomic_write_text,
    audit_export_directory,
    json_safe,
)
from digital_4739767_m8a.common import (
    NINE_MODEL_FAMILIES,
    OWNERSHIP_GBDT_14_CONFIG,
    B01ArtifactLoader,
    verify_ownership_gbdt_14_config,
)
from digital_4739767_m12d import EXPECTED_CORRECTED_B01_SHA256
from digital_4739767_m12d.b01_corrected_pipeline import (
    M12E1_MANDATORY_CHECK_KEYS,
    build_m12e2_authorization_template,
    validate_m12d_refit_authorization,
)

# HARD RUNTIME GUARD: prohibit ANY Santander model fitting during preflight
def _forbid_santander_fit(*args: Any, **kwargs: Any) -> Any:
    raise PermissionError("OwnershipHistoryGBDTRanker.fit() is strictly forbidden during Mission 12-E1 preflight.")


OwnershipHistoryGBDTRanker.fit = _forbid_santander_fit  # type: ignore[method-assign]

REQUIRED_TOP7_COLUMNS = {
    "family",
    "origin_date",
    "seed",
    "aggregation_level",
    "population_scope",
    "precision@7",
    "recall@7",
    "ndcg@7",
    "map@7",
    "hitrate@7",
    "mean_list_length",
    "coverage",
    "n_users",
    "empty_truth_users",
}
PATH_LEAK_RE = re.compile(r"(/home/|/Users/|ncodpers|customer_id|per_user_scores|private_data)", re.IGNORECASE)


def compare_arrays_bitwise_and_numeric(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Explicitly distinguish true IEEE-754 bit-for-bit equality from simple numeric equality."""
    arr_a = np.ascontiguousarray(a)
    arr_b = np.ascontiguousarray(b)
    dtype_equal = bool(arr_a.dtype == arr_b.dtype)
    shape_equal = bool(arr_a.shape == arr_b.shape)
    if not shape_equal:
        return {
            "dtype_equal": dtype_equal,
            "shape_equal": False,
            "exact_bit_equal": False,
            "exact_sha256_equal": False,
            "signed_zero_mismatch_count": None,
            "nan_mask_equal": False,
            "numeric_exact_equal": False,
            "max_abs_diff": float("inf"),
        }

    if dtype_equal:
        bytes_a = arr_a.tobytes()
        bytes_b = arr_b.tobytes()
        sha_a = hashlib.sha256(bytes_a).hexdigest()
        sha_b = hashlib.sha256(bytes_b).hexdigest()
        exact_bit_equal = bool(bytes_a == bytes_b)
        exact_sha256_equal = bool(sha_a == sha_b)
    else:
        exact_bit_equal = False
        exact_sha256_equal = False

    if np.issubdtype(arr_a.dtype, np.floating) and np.issubdtype(arr_b.dtype, np.floating):
        na = np.isnan(arr_a)
        nb = np.isnan(arr_b)
        nan_mask_equal = bool(np.array_equal(na, nb))
        fin = ~(na | nb)
        if not nan_mask_equal:
            max_abs_diff = float("inf")
            numeric_exact_equal = False
            signed_zero_mismatches = 0
        else:
            if fin.any():
                diff = np.abs(arr_a[fin].astype(np.float64) - arr_b[fin].astype(np.float64))
                max_abs_diff = float(np.max(diff))
            else:
                max_abs_diff = 0.0
            numeric_exact_equal = bool(max_abs_diff == 0.0)
            both_zero = fin & (arr_a == 0.0) & (arr_b == 0.0)
            if both_zero.any():
                signed_zero_mismatches = int((np.signbit(arr_a[both_zero]) != np.signbit(arr_b[both_zero])).sum())
            else:
                signed_zero_mismatches = 0
    else:
        nan_mask_equal = True
        signed_zero_mismatches = 0
        eq = np.array_equal(arr_a, arr_b)
        numeric_exact_equal = bool(eq)
        max_abs_diff = 0.0 if eq else float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64))))

    return {
        "dtype_equal": dtype_equal,
        "shape_equal": shape_equal,
        "exact_bit_equal": exact_bit_equal,
        "exact_sha256_equal": exact_sha256_equal,
        "signed_zero_mismatch_count": signed_zero_mismatches,
        "nan_mask_equal": nan_mask_equal,
        "numeric_exact_equal": numeric_exact_equal,
        "max_abs_diff": max_abs_diff,
    }


def independent_reference_encode_cutoff(
    eval_bundle: AsOfBundle,
    sup_bundles: dict[int, AsOfBundle],
    sup_pairs: pd.DataFrame,
) -> tuple[dict[str, dict[str, int]], np.ndarray, np.ndarray]:
    """Pure pandas/NumPy reference categorical encoder completely independent of OwnershipHistorySnapshot.

    Fits vocabulary strictly on eval_bundle.profiles[fit_mask] (date <= fit_cutoff) and encodes both
    inference users and supervised training pairs directly from bundle.profiles.
    """
    n_inf = len(eval_bundle.customer_ids)
    fit_mask = (
        np.asarray(eval_bundle.exact_snapshot_mask, dtype=bool)
        if np.asarray(eval_bundle.exact_snapshot_mask, dtype=bool).any()
        else np.ones(n_inf, dtype=bool)
    )

    def _norm_col(prof_df: pd.DataFrame, n_rows: int, col: str) -> list[str]:
        if col not in prof_df.columns:
            return ["__MISSING__"] * n_rows
        out: list[str] = []
        for raw_val in prof_df[col].tolist():
            if raw_val is None or pd.isna(raw_val):
                out.append("__MISSING__")
            else:
                s = str(raw_val)
                out.append("__MISSING__" if s.strip() == "" else s)
        return out

    ref_vocab: dict[str, dict[str, int]] = {}
    inf_cat = np.zeros((n_inf, len(CATEGORICAL_PROFILE_COLS)), dtype=np.float32)

    for ci, col in enumerate(CATEGORICAL_PROFILE_COLS):
        vals = _norm_col(eval_bundle.profiles, n_inf, col)
        fit_tokens = {vals[i] for i in range(n_inf) if fit_mask[i]}
        fit_tokens.add("__MISSING__")
        sorted_tokens = sorted(fit_tokens)
        mp = {tok: idx for idx, tok in enumerate(sorted_tokens)}
        unk_code = float(len(mp))
        ref_vocab[col] = mp
        inf_cat[:, ci] = np.array([float(mp.get(v, unk_code)) for v in vals], dtype=np.float32)

    # Pre-encode each mature origin bundle directly from sup_bundles[mo].profiles under ref_vocab
    per_origin_cat: dict[int, np.ndarray] = {}
    for mo, b_mo in sup_bundles.items():
        n_mo = len(b_mo.customer_ids)
        mat_mo = np.zeros((n_mo, len(CATEGORICAL_PROFILE_COLS)), dtype=np.float32)
        for ci, col in enumerate(CATEGORICAL_PROFILE_COLS):
            mp = ref_vocab[col]
            unk_code = float(len(mp))
            vals_mo = _norm_col(b_mo.profiles, n_mo, col)
            mat_mo[:, ci] = np.array([float(mp.get(v, unk_code)) for v in vals_mo], dtype=np.float32)
        per_origin_cat[int(mo)] = mat_mo

    # Assemble training categorical matrix in exact groupby("origin_date", sort=True) order
    parts: list[np.ndarray] = []
    for o_k, grp in sup_pairs.groupby("origin_date", sort=True):
        u_idx = grp["user_idx"].to_numpy(dtype=np.int64)
        parts.append(per_origin_cat[int(o_k)][u_idx])
    train_cat = np.vstack(parts).astype(np.float32, copy=False)
    return ref_vocab, inf_cat, train_cat


def _hash_tree_files(root: Path, *, suffixes: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Compute a deterministic cryptographic SHA-256 manifest of all matching files under root."""
    r = Path(root).resolve()
    if not r.is_dir():
        return {"exists": False, "file_count": 0, "files_sha256": {}}
    files_map: dict[str, dict[str, Any]] = {}
    for p in sorted(r.rglob("*")):
        if not p.is_file():
            continue
        if suffixes is not None and p.suffix.lower() not in suffixes:
            continue
        rel = p.relative_to(r).as_posix()
        files_map[rel] = {"size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    return {
        "exists": True,
        "file_count": len(files_map),
        "files_sha256": files_map,
    }


CACHE_VERIFIER_VERSION = "m12e1d-dual-schema-strict-v1"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
INTERMEDIATE_BLOCK_SCHEMAS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^qblock_(\d{6})\.meta\.json$"), ".npz", "neighbors_blocked_qblock"),
    (re.compile(r"^outer_grp_(.+)\.meta\.json$"), ".npz", "neighbors_blocked_outer_group"),
    (re.compile(r"^hprr_chunk_(\d{6})\.meta\.json$"), ".pkl", "hprr_feature_chunk"),
)


def verify_persistent_cache_dual_schema(primary_cache_dir: Path | None) -> dict[str, Any]:
    """Verify every JSON metadata file in the persistent cache under its exact native M06 schema.

    Distinguishes strictly between:
      1. Standard managed cache entries (`<ns>/<2-char-shard>/<key>.meta.json`) verified via
         `payload_filename` and `payload_sha256` against the exact SHA-256 of the payload on disk.
      2. Native M06 intermediate block checkpoints (`<ns>/blocks_<prefix>/<pattern>.meta.json`,
         matching `qblock_XXXXXX.meta.json` -> `.npz`, `outer_grp_<id>.meta.json` -> `.npz`, or
         `hprr_chunk_XXXXXX.meta.json` -> `.pkl`) verified via their native schema fields and `sha256`.

    Fail-closed: any missing payload, SHA-256 mismatch, unreadable metadata, unknown schema,
    quarantine record, or unexpected JSON file increments `total_real_corruptions_or_errors` and
    blocks C12. Contains strictly aggregate counts/hashes (no absolute paths or private records).
    """
    allowed_ns = set(PersistentScientificCache.ALLOWED_NAMESPACES)
    empty_ns = {
        ns: {
            "standard_total": 0,
            "standard_valid": 0,
            "intermediate_total": 0,
            "intermediate_valid": 0,
            "errors": 0,
        }
        for ns in PersistentScientificCache.ALLOWED_NAMESPACES
    }
    if primary_cache_dir is None:
        return {
            "verifier_version": CACHE_VERIFIER_VERSION,
            "cache_available": False,
            "configured_cache_dir_missing": False,
            "total_json_files_verified": 0,
            "standard_entries_total": 0,
            "standard_entries_valid": 0,
            "standard_corrupt_hashes": 0,
            "standard_total_bytes": 0,
            "intermediate_blocks_total": 0,
            "intermediate_blocks_valid": 0,
            "intermediate_corrupt_hashes": 0,
            "intermediate_blocks_bytes": 0,
            "missing_payload_files": 0,
            "unreadable_metadata_files": 0,
            "unknown_schema_files": 0,
            "unexpected_json_files": 0,
            "total_real_corruptions_or_errors": 0,
            "verified_entries_digest_sha256": hashlib.sha256(b"[]").hexdigest(),
            "by_namespace": empty_ns,
            "error_breakdown_counts": {},
        }

    cache_root = Path(primary_cache_dir).resolve()
    if not cache_root.is_dir():
        return {
            "verifier_version": CACHE_VERIFIER_VERSION,
            "cache_available": False,
            "configured_cache_dir_missing": True,
            "total_json_files_verified": 0,
            "standard_entries_total": 0,
            "standard_entries_valid": 0,
            "standard_corrupt_hashes": 0,
            "standard_total_bytes": 0,
            "intermediate_blocks_total": 0,
            "intermediate_blocks_valid": 0,
            "intermediate_corrupt_hashes": 0,
            "intermediate_blocks_bytes": 0,
            "missing_payload_files": 0,
            "unreadable_metadata_files": 0,
            "unknown_schema_files": 0,
            "unexpected_json_files": 0,
            "total_real_corruptions_or_errors": 1,
            "verified_entries_digest_sha256": hashlib.sha256(b"MISSING_CACHE_DIR").hexdigest(),
            "by_namespace": empty_ns,
            "error_breakdown_counts": {"configured_cache_dir_missing": 1},
        }

    by_ns = {ns: dict(vals) for ns, vals in empty_ns.items()}
    error_breakdown: dict[str, int] = {}

    def _bump_err(reason: str, ns_name: str | None = None) -> None:
        error_breakdown[reason] = int(error_breakdown.get(reason, 0)) + 1
        if ns_name is not None and ns_name in by_ns:
            by_ns[ns_name]["errors"] += 1

    total_json = 0
    standard_total = 0
    standard_valid = 0
    standard_corrupt = 0
    standard_bytes = 0
    intermediate_total = 0
    intermediate_valid = 0
    intermediate_corrupt = 0
    intermediate_bytes = 0
    missing_payloads = 0
    unreadable_meta = 0
    unknown_schema = 0
    unexpected_json = 0
    digest_records: list[list[Any]] = []

    for json_p in sorted(cache_root.rglob("*.json")):
        if not json_p.is_file():
            continue
        total_json += 1
        rel = json_p.relative_to(cache_root)
        rel_posix = rel.as_posix()
        parts = rel.parts

        # 1. Standard managed 2-char shard entry: <ns>/<2-char>/<key>.meta.json
        if (
            len(parts) == 3
            and parts[0] in allowed_ns
            and len(parts[1]) == 2
            and not parts[1].startswith(".")
            and parts[2].endswith(".meta.json")
        ):
            ns = parts[0]
            standard_total += 1
            by_ns[ns]["standard_total"] += 1
            try:
                meta = json.loads(json_p.read_text(encoding="utf-8"))
            except Exception:
                unreadable_meta += 1
                _bump_err("standard_unreadable_metadata", ns)
                continue
            if not isinstance(meta, dict):
                unreadable_meta += 1
                _bump_err("standard_non_dict_metadata", ns)
                continue

            payload_fn = meta.get("payload_filename")
            payload_sha = meta.get("payload_sha256")
            if (
                not isinstance(payload_fn, str)
                or not payload_fn.strip()
                or "/" in payload_fn
                or "\\" in payload_fn
                or Path(payload_fn).name != payload_fn
                or payload_fn in (".", "..")
                or not isinstance(payload_sha, str)
                or not HEX64_RE.match(payload_sha)
            ):
                unknown_schema += 1
                _bump_err("standard_invalid_or_unknown_schema", ns)
                continue

            payload_p = json_p.parent / payload_fn
            if not payload_p.is_file():
                missing_payloads += 1
                _bump_err("standard_missing_payload", ns)
                continue

            try:
                actual_sha = sha256_file(payload_p)
                sz = int(payload_p.stat().st_size + json_p.stat().st_size)
            except OSError:
                unreadable_meta += 1
                _bump_err("standard_payload_read_error", ns)
                continue

            if actual_sha != payload_sha:
                standard_corrupt += 1
                _bump_err("standard_payload_sha256_mismatch", ns)
                continue

            standard_valid += 1
            standard_bytes += sz
            by_ns[ns]["standard_valid"] += 1
            digest_records.append([rel_posix, "standard", payload_fn, actual_sha, sz])
            continue

        # 2. Intermediate block checkpoint: <ns>/blocks_<prefix>/<native_pattern>.meta.json
        if (
            len(parts) == 3
            and parts[0] in allowed_ns
            and parts[1].startswith("blocks_")
            and len(parts[1]) > len("blocks_")
            and parts[2].endswith(".meta.json")
        ):
            ns = parts[0]
            intermediate_total += 1
            by_ns[ns]["intermediate_total"] += 1

            matched_schema: tuple[re.Match[str], str, str] | None = None
            for pat, exp_ext, schema_kind in INTERMEDIATE_BLOCK_SCHEMAS:
                m = pat.match(parts[2])
                if m is not None:
                    matched_schema = (m, exp_ext, schema_kind)
                    break
            if matched_schema is None:
                unknown_schema += 1
                _bump_err("intermediate_unknown_filename_schema", ns)
                continue

            m_obj, exp_ext, schema_kind = matched_schema
            try:
                meta = json.loads(json_p.read_text(encoding="utf-8"))
            except Exception:
                unreadable_meta += 1
                _bump_err("intermediate_unreadable_metadata", ns)
                continue
            if not isinstance(meta, dict):
                unreadable_meta += 1
                _bump_err("intermediate_non_dict_metadata", ns)
                continue

            sig = meta.get("signature")
            rec_sha = meta.get("sha256")
            native_ok = (
                isinstance(sig, str)
                and bool(sig.strip())
                and isinstance(rec_sha, str)
                and bool(HEX64_RE.match(rec_sha))
            )
            if native_ok and schema_kind == "neighbors_blocked_qblock":
                b_idx = meta.get("block_idx")
                native_ok = isinstance(b_idx, int) and not isinstance(b_idx, bool) and int(b_idx) == int(m_obj.group(1))
            elif native_ok and schema_kind == "neighbors_blocked_outer_group":
                g_id = meta.get("group_id")
                g_blks = meta.get("group_blocks")
                next_r = meta.get("next_r_start")
                native_ok = (
                    isinstance(g_id, str)
                    and g_id == m_obj.group(1)
                    and isinstance(g_blks, list)
                    and isinstance(next_r, int)
                    and not isinstance(next_r, bool)
                )
            elif native_ok and schema_kind == "hprr_feature_chunk":
                c_idx = meta.get("chunk_idx")
                native_ok = isinstance(c_idx, int) and not isinstance(c_idx, bool) and int(c_idx) == int(m_obj.group(1))

            if not native_ok:
                unknown_schema += 1
                _bump_err("intermediate_invalid_or_unknown_schema", ns)
                continue

            expected_payload_fn = parts[2][: -len(".meta.json")] + exp_ext
            payload_p = json_p.parent / expected_payload_fn
            if not payload_p.is_file():
                missing_payloads += 1
                _bump_err("intermediate_missing_payload", ns)
                continue

            try:
                actual_sha = sha256_file(payload_p)
                sz = int(payload_p.stat().st_size + json_p.stat().st_size)
            except OSError:
                unreadable_meta += 1
                _bump_err("intermediate_payload_read_error", ns)
                continue

            if actual_sha != rec_sha:
                intermediate_corrupt += 1
                _bump_err("intermediate_payload_sha256_mismatch", ns)
                continue

            intermediate_valid += 1
            intermediate_bytes += sz
            by_ns[ns]["intermediate_valid"] += 1
            digest_records.append([rel_posix, schema_kind, expected_payload_fn, actual_sha, sz])
            continue

        # 3. Fail-closed on any misplaced .meta.json, quarantine JSON, or unknown JSON file
        if len(parts) >= 1 and parts[0] in allowed_ns and parts[-1].endswith(".meta.json"):
            unknown_schema += 1
            _bump_err("misplaced_or_unknown_meta_json_in_ns", parts[0])
        else:
            unexpected_json += 1
            _bump_err("unexpected_or_quarantine_json_file", parts[0] if (parts and parts[0] in allowed_ns) else None)

    total_errors = (
        standard_corrupt
        + intermediate_corrupt
        + missing_payloads
        + unreadable_meta
        + unknown_schema
        + unexpected_json
    )
    digest_sha = hashlib.sha256(
        json.dumps(digest_records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()

    return {
        "verifier_version": CACHE_VERIFIER_VERSION,
        "cache_available": True,
        "configured_cache_dir_missing": False,
        "total_json_files_verified": total_json,
        "standard_entries_total": standard_total,
        "standard_entries_valid": standard_valid,
        "standard_corrupt_hashes": standard_corrupt,
        "standard_total_bytes": standard_bytes,
        "intermediate_blocks_total": intermediate_total,
        "intermediate_blocks_valid": intermediate_valid,
        "intermediate_corrupt_hashes": intermediate_corrupt,
        "intermediate_blocks_bytes": intermediate_bytes,
        "missing_payload_files": missing_payloads,
        "unreadable_metadata_files": unreadable_meta,
        "unknown_schema_files": unknown_schema,
        "unexpected_json_files": unexpected_json,
        "total_real_corruptions_or_errors": total_errors,
        "verified_entries_digest_sha256": digest_sha,
        "by_namespace": by_ns,
        "error_breakdown_counts": dict(sorted(error_breakdown.items())),
    }


def build_historical_cryptographic_snapshot(
    *,
    primary_run_dir: Path,
    primary_cache_dir: Path | None,
    original_b01_run_dir: Path,
    original_m08a_runs_dir: Path | None,
    m07c_a04_top7_csv: Path | None,
    m07c_b03_top7_csv: Path | None,
    manifest_path: Path,
    code_root: Path,
) -> dict[str, Any]:
    """Create a deep cryptographic SHA-256 snapshot of all historical artifacts (beyond directory mtimes)."""
    cache_verified_summary = verify_persistent_cache_dual_schema(primary_cache_dir)
    cache_meta_manifest = (
        _hash_tree_files(primary_cache_dir, suffixes=(".json",))
        if (primary_cache_dir and primary_cache_dir.is_dir())
        else {"exists": False, "file_count": 0, "files_sha256": {}}
    )

    return json_safe(
        {
            "schema_version": "m12e1d-historical-crypto-snapshot-v2",
            "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "primary_run_files": _hash_tree_files(primary_run_dir),
            "primary_cache_meta_files": cache_meta_manifest,
            "primary_cache_verified_summary": cache_verified_summary,
            "original_b01_run_files": _hash_tree_files(original_b01_run_dir),
            "original_m08a_json_csv_files": (
                _hash_tree_files(original_m08a_runs_dir, suffixes=(".json", ".csv", ".txt", ".md"))
                if (original_m08a_runs_dir and original_m08a_runs_dir.is_dir())
                else {"exists": False, "file_count": 0, "files_sha256": {}}
            ),
            "single_files_sha256": {
                "manifest": sha256_file(manifest_path) if manifest_path.is_file() else None,
                "m07c_a04_top7_csv": sha256_file(m07c_a04_top7_csv) if (m07c_a04_top7_csv and m07c_a04_top7_csv.is_file()) else None,
                "m07c_b03_top7_csv": sha256_file(m07c_b03_top7_csv) if (m07c_b03_top7_csv and m07c_b03_top7_csv.is_file()) else None,
                "bundle_delivery_sha256sums": sha256_file(code_root / "DELIVERY_SHA256SUMS.txt")
                if (code_root / "DELIVERY_SHA256SUMS.txt").is_file()
                else None,
                "corrected_b01_py": sha256_file(code_root / "src" / "digital_4739767_m7c" / "b01_ownership_gbdt.py"),
                "frozen_m06_pipeline_code": compute_pipeline_code_sha256(),
            },
        }
    )


def compare_historical_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare pre-run and post-run cryptographic manifests file by file (strict dual-schema cache check)."""
    diffs: dict[str, dict[str, Any]] = {}
    all_identical = True
    for tree_key in ("primary_run_files", "primary_cache_meta_files", "original_b01_run_files", "original_m08a_json_csv_files"):
        b_map = before.get(tree_key, {}).get("files_sha256", {})
        a_map = after.get(tree_key, {}).get("files_sha256", {})
        b_keys = set(b_map.keys())
        a_keys = set(a_map.keys())
        added = sorted(a_keys - b_keys)
        deleted = sorted(b_keys - a_keys)
        modified = sorted(k for k in (a_keys & b_keys) if a_map[k] != b_map[k])
        ok = (len(added) == 0 and len(deleted) == 0 and len(modified) == 0)
        if not ok:
            all_identical = False
        diffs[tree_key] = {
            "files_checked": len(a_keys),
            "added_count": len(added),
            "deleted_count": len(deleted),
            "modified_count": len(modified),
            "identical": ok,
        }
    single_ok = before.get("single_files_sha256") == after.get("single_files_sha256")
    b_cache = before.get("primary_cache_verified_summary", {})
    a_cache = after.get("primary_cache_verified_summary", {})
    cache_summary_identical = (b_cache == a_cache) and (a_cache.get("verifier_version") == CACHE_VERIFIER_VERSION)
    cache_zero_real_corrupt = (
        a_cache.get("verifier_version") == CACHE_VERIFIER_VERSION
        and not bool(a_cache.get("configured_cache_dir_missing", True))
        and int(a_cache.get("total_real_corruptions_or_errors", 1)) == 0
        and int(a_cache.get("standard_corrupt_hashes", 1)) == 0
        and int(a_cache.get("intermediate_corrupt_hashes", 1)) == 0
        and int(a_cache.get("missing_payload_files", 1)) == 0
        and int(a_cache.get("unreadable_metadata_files", 1)) == 0
        and int(a_cache.get("unknown_schema_files", 1)) == 0
        and int(a_cache.get("unexpected_json_files", 1)) == 0
        and int(a_cache.get("standard_entries_valid", -1)) == int(a_cache.get("standard_entries_total", -2))
        and int(a_cache.get("intermediate_blocks_valid", -1)) == int(a_cache.get("intermediate_blocks_total", -2))
        and (
            int(a_cache.get("standard_entries_valid", 0)) + int(a_cache.get("intermediate_blocks_valid", 0))
            == int(a_cache.get("total_json_files_verified", -1))
        )
    )
    cache_ok = cache_summary_identical and cache_zero_real_corrupt
    if not (single_ok and cache_ok):
        all_identical = False
    return {
        "all_historical_files_cryptographically_unchanged": all_identical,
        "tree_diffs": diffs,
        "single_files_identical": single_ok,
        "primary_cache_summary_identical": cache_summary_identical,
        "primary_cache_zero_real_corruptions": cache_zero_real_corrupt,
        "primary_cache_summary_identical_and_zero_corrupt": cache_ok,
    }


def discover_and_verify_top7_sources(
    *,
    m07c_runs_dir: Path | None,
    m07c_a04_top7_csv: Path | None,
    m07c_b03_top7_csv: Path | None,
    outer_origins: list[int],
    fit_seeds: list[int],
    require_all_8_non_b01_families: bool = True,
) -> dict[str, Any]:
    """Verify uniqueness (count == 1), SHA-256 identity, schema, and 8-family coverage of Top-7 CSV sources."""
    def _find_unique(filename: str) -> list[Path]:
        if m07c_runs_dir is None or not m07c_runs_dir.is_dir():
            return []
        hits: list[Path] = []
        for p in sorted(m07c_runs_dir.rglob(filename)):
            if not p.is_file():
                continue
            rel_s = p.relative_to(m07c_runs_dir).as_posix()
            if "export_final_for_audit" in rel_s or "aggregate_export_staging" in rel_s:
                continue
            hits.append(p.resolve())
        return hits

    a04_hits = _find_unique("TOP7_METRICS.csv")
    b03_hits = _find_unique("B03_REGENERATED_TOP7_METRICS.csv")

    uniqueness_ok = True
    errors: list[str] = []

    if m07c_runs_dir is not None:
        if len(a04_hits) != 1:
            uniqueness_ok = False
            errors.append(f"Expected exactly 1 TOP7_METRICS.csv under m07c_runs_dir, found {len(a04_hits)}.")
        if len(b03_hits) != 1:
            uniqueness_ok = False
            errors.append(f"Expected exactly 1 B03_REGENERATED_TOP7_METRICS.csv under m07c_runs_dir, found {len(b03_hits)}.")

    resolved_a04 = m07c_a04_top7_csv.resolve() if m07c_a04_top7_csv else (a04_hits[0] if len(a04_hits) == 1 else None)
    resolved_b03 = m07c_b03_top7_csv.resolve() if m07c_b03_top7_csv else (b03_hits[0] if len(b03_hits) == 1 else None)

    if len(a04_hits) == 1 and resolved_a04 is not None and resolved_a04 != a04_hits[0]:
        uniqueness_ok = False
        errors.append("Provided --m07c-a04-top7-csv does not match the unique TOP7_METRICS.csv found under m07c_runs_dir.")
    if len(b03_hits) == 1 and resolved_b03 is not None and resolved_b03 != b03_hits[0]:
        uniqueness_ok = False
        errors.append("Provided --m07c-b03-top7-csv does not match the unique B03_REGENERATED_TOP7_METRICS.csv found under m07c_runs_dir.")

    a04_info: dict[str, Any] = {"present": False}
    b03_info: dict[str, Any] = {"present": False}
    covered_keys: set[tuple[str, int, str, str]] = set()
    covered_families: set[str] = set()

    for label, p, info in (("a04", resolved_a04, a04_info), ("b03", resolved_b03, b03_info)):
        if p is None or not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing or empty {label} Top-7 CSV.")
            continue
        df = pd.read_csv(p)
        missing_cols = sorted(REQUIRED_TOP7_COLUMNS - set(df.columns))
        per_seed = df.loc[df["aggregation_level"].astype(str) == "per_seed"] if "aggregation_level" in df.columns else pd.DataFrame()
        fams = sorted(per_seed["family"].astype(str).unique().tolist()) if (not per_seed.empty and "family" in per_seed.columns) else []
        info.update(
            {
                "present": True,
                "filename": p.name,
                "sha256": sha256_file(p),
                "size_bytes": int(p.stat().st_size),
                "total_rows": int(len(df)),
                "per_seed_rows": int(len(per_seed)),
                "missing_required_columns": missing_cols,
                "families": fams,
            }
        )
        if missing_cols:
            errors.append(f"{label} Top-7 CSV missing required columns: {missing_cols}.")
            continue
        for _, row in per_seed.iterrows():
            fam = str(row["family"])
            covered_families.add(fam)
            covered_keys.add((fam, int(row["origin_date"]), str(row["seed"]), str(row["population_scope"])))

    expected_other_families = [f for f in NINE_MODEL_FAMILIES if f != "ownership_history_gbdt"]
    missing_families = sorted(set(expected_other_families) - covered_families)
    missing_cells = 0
    if require_all_8_non_b01_families:
        for fam in expected_other_families:
            for orig in outer_origins:
                for seed in fit_seeds:
                    for scope in ("p3_all", "adopter_conditional"):
                        if (fam, int(orig), str(int(seed)), scope) not in covered_keys:
                            missing_cells += 1
        if missing_families:
            errors.append(f"Top-7 sources missing non-B01 families: {missing_families}.")
        if missing_cells > 0:
            errors.append(f"Top-7 sources missing {missing_cells} (family, origin, seed, scope) per-seed cells.")

    ok = uniqueness_ok and (len(errors) == 0)
    return {
        "verified": ok,
        "a04_matches_found": len(a04_hits) if m07c_runs_dir is not None else (1 if a04_info["present"] else 0),
        "b03_matches_found": len(b03_hits) if m07c_runs_dir is not None else (1 if b03_info["present"] else 0),
        "a04": a04_info,
        "b03": b03_info,
        "covered_non_b01_families": sorted(covered_families - {"ownership_history_gbdt"}),
        "missing_non_b01_families": missing_families,
        "missing_per_seed_cells_count": missing_cells,
        "errors": errors,
    }


def _collect_leaf_str_values(obj: Any, acc: list[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_leaf_str_values(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_leaf_str_values(item, acc)
    elif isinstance(obj, str):
        acc.append(obj)


def run_complete_m12e1_preflight(
    *,
    primary_run_dir: Path,
    primary_cache_dir: Path | None,
    original_b01_run_dir: Path,
    original_m08a_runs_dir: Path | None,
    m07c_runs_dir: Path | None,
    m07c_a04_top7_csv: Path | None,
    m07c_b03_top7_csv: Path | None,
    data_root: Path,
    manifest_path: Path,
    output_dir: Path,
    pre_snapshot_json: Path | None,
    code_root: Path = ROOT,
    synthetic_relax_m06_counts: bool = False,
    max_positive_pairs: int | None = None,
) -> dict[str, Any]:
    """Run all 14 mandatory Mission 12-E1 read-only preflight checks and emit strict PASS/BLOCKED/INCONCLUSIVE verdict."""
    out_dir = Path(output_dir).resolve()
    protected = [primary_run_dir, primary_cache_dir, original_b01_run_dir, original_m08a_runs_dir, data_root, code_root]
    assert_disjoint_path(out_dir, protected, label="m12e1_preflight_output_dir")

    verdict_path = out_dir / "M12E1_COMPLETE_PREFLIGHT_VERDICT.json"
    if verdict_path.exists():
        raise FileExistsError(
            f"Refusing to reuse preflight directory '{out_dir}': '{verdict_path.name}' already exists."
        )

    rep_path = out_dir / "M12D_PREFLIGHT_REPORT.json"
    tpl_step01_path = out_dir / "M12D_AUTHORIZATION_TEMPLATE.json"
    if not rep_path.is_file() or not tpl_step01_path.is_file():
        raise FileNotFoundError(
            f"Missing Step-01 outputs in '{out_dir}' (M12D_PREFLIGHT_REPORT.json / M12D_AUTHORIZATION_TEMPLATE.json)."
        )

    rep_sha = sha256_file(rep_path)
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    tpl_step01 = json.loads(tpl_step01_path.read_text(encoding="utf-8"))

    # Load authorized data strictly read-only
    mres = verify_private_manifest(data_root, manifest_path)
    resolved = mres["resolved_paths"]
    products_df, product_ids = load_products_catalog(
        Path(resolved["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = load_santander_panel_normalized(
        Path(resolved["banking_nba_data/santander_raw/train_ver2.csv"]),
        product_ids=product_ids,
    )
    ctx = PrimaryRunContext(
        primary_run_dir=primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=primary_cache_dir,
    )
    orig_b01_loader = B01ArtifactLoader(original_b01_run_dir)
    panel_dates = sorted(int(d) for d in panel_df["date_int"].unique().tolist())
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    eff_max_pos = max_positive_pairs if max_positive_pairs is not None else rt_hw.get("max_positive_pairs", 50000)
    neg_per_pos = int(rt_hw.get("negatives_per_positive", 4))

    checks: dict[str, dict[str, Any]] = {}
    raw_tokens_for_privacy: set[str] = set()

    # ------------------------------------------------------------------
    # C01: True bit-for-bit invariance of 20150728 validation inputs
    # ------------------------------------------------------------------
    val_orig = int(ctx.validation_origin)
    val_bundle = ctx.get_bundle(val_orig)
    val_mature = mature_training_origins_for_cutoff(panel_dates, val_orig, ctx.horizon_months)
    val_origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in val_mature]
    val_sup_bundles = {mo: b for (b, _), mo in zip(val_origin_pairs, val_mature)}
    val_ns_cfg = NegativeSamplingConfig(
        mode="corrected_temporal",
        negatives_per_positive=neg_per_pos,
        replace=False,
        distribution="uniform",
        max_positive_pairs=eff_max_pos,
        exclude_censored_horizons=True,
        require_exact_origin_snapshot=True,
        weighting="unit",
        random_state=42,
    )
    val_sup_pairs, _ = sample_multi_origin_corrected_temporal(val_origin_pairs, val_ns_cfg, fit_cutoff_date=val_orig)
    val_cache: dict[Any, OwnershipHistorySnapshot] = {}
    rk_v1 = OwnershipHistoryGBDTRanker(random_state=42)
    x_v1, y_v1, _ = rk_v1._resolve_cutoff_snapshots_and_matrix(
        val_bundle, panel_df, val_sup_pairs, val_sup_bundles, snapshot_cache=val_cache, strict_corrected_mode=True
    )
    rk_v2 = OwnershipHistoryGBDTRanker(random_state=42)
    x_v2, y_v2, _ = rk_v2._resolve_cutoff_snapshots_and_matrix(
        val_bundle, panel_df, val_sup_pairs, val_sup_bundles, snapshot_cache=val_cache, strict_corrected_mode=True
    )
    # Direct original-semantics single-cutoff reference (empty cache at validation)
    ref_v_inf, ref_v_vocab = OwnershipHistorySnapshot.from_panel(panel_df, val_bundle, cat_vocab=None)
    ref_v_parts = [
        OwnershipHistorySnapshot.from_panel(panel_df, val_sup_bundles[int(ok)], cat_vocab=ref_v_vocab)[0].build_pair_matrix(
            grp["user_idx"].to_numpy(dtype=np.int64), grp["item_idx"].to_numpy(dtype=np.int64)
        )
        for ok, grp in val_sup_pairs.groupby("origin_date", sort=True)
    ]
    x_v_ref = np.vstack(ref_v_parts)
    # Completely independent reference categorical check on validation 20150728
    val_indep_vocab, val_indep_inf_cat, val_indep_tr_cat = independent_reference_encode_cutoff(
        val_bundle, val_sup_bundles, val_sup_pairs
    )
    val_fnames, _ = rk_v1.inference_snapshot_.feature_names()
    val_cat_idx = [i for i, nm in enumerate(val_fnames) if nm.startswith("cat_")]

    cmp_v_train = compare_arrays_bitwise_and_numeric(x_v1, x_v_ref)
    cmp_v_reuse = compare_arrays_bitwise_and_numeric(x_v1, x_v2)
    cmp_v_inf_cat = compare_arrays_bitwise_and_numeric(rk_v1.inference_snapshot_.cat_demographics, val_indep_inf_cat)
    cmp_v_tr_cat = compare_arrays_bitwise_and_numeric(x_v1[:, val_cat_idx], val_indep_tr_cat)

    val_inv_s01 = rep.get("validation_20150728_invariance", {})
    c01_ok = (
        rep.get("status") == "PASS"
        and rep.get("model_fit_calls_executed") == 0
        and val_inv_s01.get("validation_invariance_verified") is True
        and cmp_v_train["exact_bit_equal"] is True
        and cmp_v_reuse["exact_bit_equal"] is True
        and cmp_v_inf_cat["exact_bit_equal"] is True
        and cmp_v_tr_cat["exact_bit_equal"] is True
        and np.array_equal(y_v1, y_v2)
        and (rk_v1.inference_snapshot_.cat_vocab == val_indep_vocab)
    )
    checks["c01_val_20150728_bit_invariance"] = {
        "status": "PASS" if c01_ok else "FAIL",
        "script01_status": rep.get("status"),
        "train_vs_original_val_ref": cmp_v_train,
        "train_cache_reuse": cmp_v_reuse,
        "inference_cat_vs_independent_ref": cmp_v_inf_cat,
        "train_cat_vs_independent_ref": cmp_v_tr_cat,
    }
    del val_cache, x_v1, x_v2, x_v_ref, ref_v_inf
    gc.collect()

    # ------------------------------------------------------------------
    # C02: Validity of preserving ownership_gbdt_14
    # ------------------------------------------------------------------
    c02_err = None
    orig_winner_cfg = orig_b01_loader.summary.get("winner_config")
    try:
        verify_ownership_gbdt_14_config(OWNERSHIP_GBDT_14_CONFIG)
        if isinstance(orig_winner_cfg, dict):
            verify_ownership_gbdt_14_config(orig_winner_cfg)
        else:
            c02_err = "missing_winner_config_in_original_b01_summary"
    except Exception as exc:
        c02_err = f"{type(exc).__name__}:{exc}"
    c02_ok = c01_ok and (c02_err is None) and (val_inv_s01.get("ownership_gbdt_14_preserved_without_retuning") is True)
    checks["c02_ownership_gbdt_14_validity"] = {
        "status": "PASS" if c02_ok else "FAIL",
        "frozen_config_id": OWNERSHIP_GBDT_14_CONFIG["configuration_id"],
        "original_b01_winner_verified": c02_err is None,
        "retuning_of_18_validation_configs_required": False if c02_ok else None,
        "error": c02_err,
    }

    # ------------------------------------------------------------------
    # C03, C04, C05, C07, C08, C09 across validation + 3 outer cutoffs
    # ------------------------------------------------------------------
    cat_summary_per_cutoff: dict[str, Any] = {}
    c03_ok = True
    max_vocab_size_observed = 0

    c04_mismatch_cells = 0
    c04_max_abs_diff = 0.0
    c04_all_bit_equal = True
    c04_ok = True

    c05_noncat_count: int | None = None
    c05_max_abs_diff = 0.0
    c05_all_bit_equal = True
    c05_outer_sets_checked = 0
    c05_ok = True

    c07_ok = True
    c07_details: dict[str, Any] = {}

    c08_ok = True
    c08_details: dict[str, Any] = {}

    c09_ok = True
    c09_all_bit_equal = True
    c09_max_resume_diff = 0.0

    # Cache independent local-origin snapshots once per mature origin so all 9 outer sets check 142 features fast
    local_origin_ref_snaps: dict[int, OwnershipHistorySnapshot] = {}

    # Historical cohort_and_censoring diagnostics from M06 aggregate_outputs.json
    hist_coh_diag = ctx.aggregate_export.get("aggregate_summary", {}).get("cohort_and_censoring", {})

    for cutoff in [int(ctx.validation_origin)] + [int(o) for o in ctx.outer_origins]:
        bundle = ctx.get_bundle(cutoff)
        bundle.assert_no_future_leakage()
        outcomes = ctx.get_outcomes(cutoff)
        coh = ctx.get_cohort(cutoff)
        exp_coh_sha = ctx.get_expected_cohort_sha256(cutoff)
        c_idx = coh.selected_user_indices
        ordered_cids = tuple(bundle.customer_ids[int(i)] for i in c_idx)
        elig = bundle.eligible_candidates[c_idx]
        truth = outcomes.corrected_targets[c_idx]
        owned_elig_viol = int((elig & (bundle.ownership_state[c_idx] == STATE_OWNED)).sum())

        # B5: Rebuild directly from raw panel_df and compare bit-for-bit against historical M06 cached bundle/outcomes!
        rebuilt_bundle = build_as_of_bundle(panel_df, cutoff, product_ids, policy=ctx.policy)
        rebuilt_outcomes = extract_horizon_outcomes(panel_df, rebuilt_bundle, horizon_months=ctx.horizon_months, policy=ctx.policy)
        cmp_elig = compare_arrays_bitwise_and_numeric(rebuilt_bundle.eligible_candidates, bundle.eligible_candidates)
        cmp_truth = compare_arrays_bitwise_and_numeric(rebuilt_outcomes.corrected_targets, outcomes.corrected_targets)
        cmp_own = compare_arrays_bitwise_and_numeric(rebuilt_bundle.ownership_state, bundle.ownership_state)
        cmp_unc = compare_arrays_bitwise_and_numeric(rebuilt_outcomes.uncensored_mask, outcomes.uncensored_mask)
        cmp_exact = compare_arrays_bitwise_and_numeric(rebuilt_bundle.exact_snapshot_mask, bundle.exact_snapshot_mask)
        cids_exact = (rebuilt_bundle.customer_ids == bundle.customer_ids) and (rebuilt_bundle.product_ids == bundle.product_ids)

        # Compare describe_p3_followup_slices & cohort summary against archived M06 aggregate_outputs.json
        cur_slices = describe_p3_followup_slices(coh, bundle, outcomes)
        cur_coh_sum = coh.summary()
        if cutoff == int(ctx.validation_origin):
            hist_entry = hist_coh_diag.get("validation_origin", {})
        else:
            hist_entry = hist_coh_diag.get("outer_origins", {}).get(str(cutoff), {})
        hist_slices = hist_entry.get("followup_slices")
        hist_coh_sum = hist_entry.get("cohort")
        slices_match = (hist_slices is not None) and (json_safe(cur_slices) == json_safe(hist_slices))
        coh_sum_match = (hist_coh_sum is not None) and (json_safe(cur_coh_sum) == json_safe(hist_coh_sum))

        coh_ok = (
            exp_coh_sha is not None
            and coh.cohort_sha256 == exp_coh_sha
            and ordered_cids == coh.selected_customer_ids
            and cids_exact
            and cmp_elig["exact_bit_equal"]
            and cmp_truth["exact_bit_equal"]
            and cmp_own["exact_bit_equal"]
            and cmp_unc["exact_bit_equal"]
            and cmp_exact["exact_bit_equal"]
            and slices_match
            and coh_sum_match
            and owned_elig_viol == 0
        )
        if not coh_ok:
            c07_ok = False
        c07_details[str(cutoff)] = {
            "cohort_sha256": coh.cohort_sha256,
            "expected_cohort_sha256_match": bool(exp_coh_sha is not None and coh.cohort_sha256 == exp_coh_sha),
            "n_users": int(len(c_idx)),
            "eligible_candidates_bit_equal_vs_historical_cache": cmp_elig["exact_bit_equal"],
            "corrected_targets_bit_equal_vs_historical_cache": cmp_truth["exact_bit_equal"],
            "ownership_state_bit_equal_vs_historical_cache": cmp_own["exact_bit_equal"],
            "uncensored_mask_bit_equal_vs_historical_cache": cmp_unc["exact_bit_equal"],
            "m06_aggregate_cohort_summary_exact_match": coh_sum_match,
            "m06_aggregate_followup_slices_exact_match": slices_match,
            "owned_eligible_violations": owned_elig_viol,
        }
        del rebuilt_bundle, rebuilt_outcomes

        # C03: Check 5 categorical profile variables at cutoff
        snap_inf, vocab = OwnershipHistorySnapshot.from_panel(panel_df, bundle, cat_vocab=None, fit_cutoff_date=cutoff)
        col_info: dict[str, Any] = {}
        for col in CATEGORICAL_PROFILE_COLS:
            mp = vocab.get(col)
            ok_col = (
                isinstance(mp, dict)
                and "__MISSING__" in mp
                and set(mp.values()) == set(range(len(mp)))
                and len(mp) < HIST_GBDT_MAX_BINS
            )
            if not ok_col:
                c03_ok = False
            if isinstance(mp, dict):
                max_vocab_size_observed = max(max_vocab_size_observed, len(mp))
                for tok in mp.keys():
                    if tok != "__MISSING__":
                        raw_tokens_for_privacy.add(str(tok))
            col_info[col] = {
                "vocab_size": len(mp) if isinstance(mp, dict) else 0,
                "unk_code": float(len(mp)) if isinstance(mp, dict) else None,
                "contiguous_with_missing_and_under_255": ok_col,
            }
        cat_summary_per_cutoff[str(cutoff)] = {"cat_vocab_digest": snap_inf.cat_vocab_digest, "columns": col_info}

        mature = mature_training_origins_for_cutoff(panel_dates, cutoff, ctx.horizon_months)
        horizon_ok = bool(mature) and all(add_months_yyyymmdd(int(mo), ctx.horizon_months) <= cutoff for mo in mature)
        origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature]
        sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature)}
        for b_m in sup_bundles.values():
            b_m.assert_no_future_leakage()

        if cutoff == int(ctx.validation_origin):
            validate_supervised_inputs(
                fit_cutoff_date=cutoff,
                pairs_df=val_sup_pairs,
                supervised_bundles=sup_bundles,
                inference_product_ids=bundle.product_ids,
                strict_corrected_mode=True,
            )
            c08_details[str(cutoff)] = {"mature_origins": mature, "horizon_maturity_ok": horizon_ok, "supervised_inputs_valid": True}
            if not horizon_ok:
                c08_ok = False
            del snap_inf
            gc.collect()
            continue

        # Ensure independent local-origin reference snapshots exist for all mature origins (for 9/9 B6 check)
        for mo in mature:
            if int(mo) not in local_origin_ref_snaps:
                s_loc, _ = OwnershipHistorySnapshot.from_panel(panel_df, sup_bundles[mo], cat_vocab=None, fit_cutoff_date=mo)
                local_origin_ref_snaps[int(mo)] = s_loc

        cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}
        seed_digests: list[str] = []
        f_names, _ = snap_inf.feature_names()
        cat_idx = [i for i, nm in enumerate(f_names) if nm.startswith("cat_")]
        noncat_idx = [i for i, nm in enumerate(f_names) if not nm.startswith("cat_")]
        c05_noncat_count = len(noncat_idx)
        if len(cat_idx) != 5 or len(noncat_idx) != 142:
            c05_ok = False

        for seed in ctx.fit_seeds:
            ns_cfg = NegativeSamplingConfig(
                mode="corrected_temporal",
                negatives_per_positive=neg_per_pos,
                replace=False,
                distribution="uniform",
                max_positive_pairs=eff_max_pos,
                exclude_censored_horizons=True,
                require_exact_origin_snapshot=True,
                weighting="unit",
                random_state=int(seed),
            )
            sup_pairs, _ = sample_multi_origin_corrected_temporal(origin_pairs, ns_cfg, fit_cutoff_date=cutoff)
            validate_supervised_inputs(
                fit_cutoff_date=cutoff,
                pairs_df=sup_pairs,
                supervised_bundles=sup_bundles,
                inference_product_ids=bundle.product_ids,
                strict_corrected_mode=True,
            )
            rk = OwnershipHistoryGBDTRanker(random_state=int(seed))
            x_corr, _, _ = rk._resolve_cutoff_snapshots_and_matrix(
                bundle, panel_df, sup_pairs, sup_bundles, snapshot_cache=cutoff_cache, strict_corrected_mode=True
            )
            digs = set(rk.training_origin_vocab_digests_.values()) | {rk.cat_vocab_digest_}
            seed_digests.append(rk.cat_vocab_digest_)
            if len(digs) != 1 or rk.cat_vocab_digest_ != snap_inf.cat_vocab_digest:
                c04_ok = False

            # B8: Completely independent categorical reference encoder (NEVER calls OwnershipHistorySnapshot!)
            indep_vocab, indep_inf_cat, indep_tr_cat = independent_reference_encode_cutoff(bundle, sup_bundles, sup_pairs)
            cmp_tr_cat = compare_arrays_bitwise_and_numeric(x_corr[:, cat_idx], indep_tr_cat)
            cmp_inf_cat = compare_arrays_bitwise_and_numeric(rk.inference_snapshot_.cat_demographics, indep_inf_cat)
            c04_max_abs_diff = max(c04_max_abs_diff, cmp_tr_cat["max_abs_diff"], cmp_inf_cat["max_abs_diff"])
            c04_mismatch_cells += int((x_corr[:, cat_idx] != indep_tr_cat).sum()) + int(
                (rk.inference_snapshot_.cat_demographics != indep_inf_cat).sum()
            )
            if not (cmp_tr_cat["exact_bit_equal"] and cmp_inf_cat["exact_bit_equal"] and rk.inference_snapshot_.cat_vocab == indep_vocab):
                c04_all_bit_equal = False
                c04_ok = False

            # B6 & B7: Verify ALL 142 non-profile-cat features bit-for-bit for ALL 9 outer (cutoff, seed) sets!
            nc_parts = [
                local_origin_ref_snaps[int(o_k)].build_pair_matrix(
                    grp["user_idx"].to_numpy(dtype=np.int64), grp["item_idx"].to_numpy(dtype=np.int64)
                )[:, noncat_idx]
                for o_k, grp in sup_pairs.groupby("origin_date", sort=True)
            ]
            x_nc_ref = np.vstack(nc_parts)
            cmp_nc = compare_arrays_bitwise_and_numeric(x_corr[:, noncat_idx], x_nc_ref)
            c05_max_abs_diff = max(c05_max_abs_diff, cmp_nc["max_abs_diff"])
            c05_outer_sets_checked += 1
            if not (cmp_nc["exact_bit_equal"] and cmp_nc["numeric_exact_equal"]):
                c05_all_bit_equal = False
                c05_ok = False
            del x_nc_ref

            # C09: Cached reuse vs cold-cache resume bit-for-bit equality (on last seed per cutoff)
            if int(seed) == int(ctx.fit_seeds[-1]):
                rk_cold = OwnershipHistoryGBDTRanker(random_state=int(seed))
                x_cold, _, _ = rk_cold._resolve_cutoff_snapshots_and_matrix(
                    bundle, panel_df, sup_pairs, sup_bundles, snapshot_cache={}, strict_corrected_mode=True
                )
                cmp_res = compare_arrays_bitwise_and_numeric(x_corr, x_cold)
                c09_max_resume_diff = max(c09_max_resume_diff, cmp_res["max_abs_diff"])
                if not (cmp_res["exact_bit_equal"] and rk_cold.cat_vocab_digest_ == rk.cat_vocab_digest_):
                    c09_all_bit_equal = False
                    c09_ok = False
                del x_cold

            del x_corr

        if len(set(seed_digests)) != 1:
            c09_ok = False
        c08_details[str(cutoff)] = {"mature_origins": mature, "horizon_maturity_ok": horizon_ok, "supervised_inputs_valid": True}
        if not horizon_ok:
            c08_ok = False
        del cutoff_cache, snap_inf
        gc.collect()

    del local_origin_ref_snaps
    gc.collect()

    # Run M07-C A01 full integrity audit (replays all 9 HPRR score matrices against elig & truth + verifies all 225 NPY + 462 ckpts + cache hashes!)
    a01_report = run_a01_integrity_audit(
        ctx,
        output_dir=None,
        strict_enset_expectations=not synthetic_relax_m06_counts,
        verify_cache_hashes=True,
    )
    a01_ok = a01_report.get("status") == "PASS"
    if not a01_ok:
        c07_ok = False

    checks["c03_five_cat_vars_coherence_per_cutoff"] = {
        "status": "PASS" if c03_ok else "FAIL",
        "max_vocab_size_observed": max_vocab_size_observed,
        "hist_gbdt_max_bins": HIST_GBDT_MAX_BINS,
        "cutoffs": cat_summary_per_cutoff,
    }
    checks["c04_zero_semantic_mismatch_after_correction"] = {
        "status": "PASS"
        if (c04_ok and c04_all_bit_equal and c04_mismatch_cells == 0 and rep.get("all_9_outer_fits_single_vocab_consistent") is True)
        else "FAIL",
        "independent_reference_encoder_used": True,
        "outer_cat_mismatch_cells": c04_mismatch_cells,
        "outer_cat_exact_bit_equal": c04_all_bit_equal,
        "outer_cat_max_abs_diff": c04_max_abs_diff,
    }
    checks["c05_142_other_features_invariance"] = {
        "status": "PASS"
        if (c05_ok and c05_all_bit_equal and c05_noncat_count == 142 and c05_outer_sets_checked == 9 and c05_max_abs_diff == 0.0)
        else "FAIL",
        "non_profile_cat_feature_count": c05_noncat_count,
        "outer_pair_sets_verified_out_of_9": c05_outer_sets_checked,
        "outer_noncat_exact_bit_equal": c05_all_bit_equal,
        "outer_noncat_max_abs_diff": c05_max_abs_diff,
    }

    # ------------------------------------------------------------------
    # C06: Nine training pair sets preserved
    # ------------------------------------------------------------------
    outer_rows = rep.get("outer_preflight_checks", [])
    c06_ok = (
        rep.get("all_9_outer_pair_hashes_match_original_b01") is True
        and len(outer_rows) == 9
        and all(bool(r.get("pair_sha256_exact_match")) for r in outer_rows)
    )
    checks["c06_nine_training_pair_sets_preserved"] = {
        "status": "PASS" if c06_ok else "FAIL",
        "verified_outer_pair_sets": sum(1 for r in outer_rows if r.get("pair_sha256_exact_match")),
        "expected_outer_pair_sets": 9,
    }
    cache_zero_misses_ok = (not ctx.cache_reader.available) or (ctx.cache_reader.misses == 0 and ctx.cache_reader.hits > 0)
    if not cache_zero_misses_ok:
        c07_ok = False

    checks["c07_cohorts_candidates_targets_preserved"] = {
        "status": "PASS" if c07_ok else "FAIL",
        "historical_cache_available": bool(ctx.cache_reader.available),
        "historical_cache_hits": int(ctx.cache_reader.hits),
        "historical_cache_misses": int(ctx.cache_reader.misses),
        "historical_cache_zero_misses_ok": cache_zero_misses_ok,
        "a01_hprr_score_to_k5_replay_status": a01_report.get("status"),
        "a01_hprr_score_checks_verified": len(a01_report.get("hprr_score_recomputation_checks", [])),
        "cutoffs": c07_details,
    }
    checks["c08_label_temporal_maturity"] = {
        "status": "PASS" if c08_ok else "FAIL",
        "horizon_months": int(ctx.horizon_months),
        "cutoffs": c08_details,
    }
    checks["c09_seed_and_resume_invariance"] = {
        "status": "PASS" if (c09_ok and c09_all_bit_equal) else "FAIL",
        "cold_resume_vs_cached_exact_bit_equal": c09_all_bit_equal,
        "cold_resume_vs_cached_max_abs_diff": c09_max_resume_diff,
    }

    # ------------------------------------------------------------------
    # C10: scikit-learn categorical + unk_code compatibility on ENSET (PURE SYNTHETIC, 0 Santander rows)
    # ------------------------------------------------------------------
    c10_err = None
    synthetic_smoke_fits = 0
    try:
        rng = np.random.default_rng(42)
        test_card = max(4, max_vocab_size_observed)
        cats_a = np.tile(np.arange(test_card + 1, dtype=np.float32), 4)
        x_tr_a = np.column_stack([cats_a, rng.normal(size=len(cats_a)).astype(np.float32)])
        y_tr_a = (rng.random(len(cats_a)) > 0.5).astype(np.int64)
        clf_a = HistGradientBoostingClassifier(max_iter=2, min_samples_leaf=5, categorical_features=[0], random_state=42)
        clf_a.fit(x_tr_a, y_tr_a)
        synthetic_smoke_fits += 1
        p_a = clf_a.predict_proba(np.array([[float(test_card), 0.1]], dtype=np.float32))

        cats_b = np.tile(np.arange(test_card, dtype=np.float32), 4)
        x_tr_b = np.column_stack([cats_b, rng.normal(size=len(cats_b)).astype(np.float32)])
        y_tr_b = (rng.random(len(cats_b)) > 0.5).astype(np.int64)
        clf_b = HistGradientBoostingClassifier(max_iter=2, min_samples_leaf=5, categorical_features=[0], random_state=42)
        clf_b.fit(x_tr_b, y_tr_b)
        synthetic_smoke_fits += 1
        p_b = clf_b.predict_proba(np.array([[float(test_card), 0.1]], dtype=np.float32))
        assert np.isfinite(p_a).all() and np.isfinite(p_b).all()
    except Exception as exc:
        c10_err = f"{type(exc).__name__}:{exc}"
    c10_ok = (c10_err is None) and (max_vocab_size_observed < HIST_GBDT_MAX_BINS)
    checks["c10_sklearn_encoding_compat_on_enset"] = {
        "status": "PASS" if c10_ok else "FAIL",
        "sklearn_version": str(sklearn.__version__),
        "santander_model_fits_executed": 0,
        "santander_rows_used_in_compat_check": 0,
        "synthetic_sklearn_compat_smoke_fits_executed": synthetic_smoke_fits,
        "synthetic_data_source": "PURE_SYNTHETIC_IN_MEMORY_TOY_ARRAYS_ZERO_SANTANDER_ROWS",
        "synthetic_unk_train_and_inference_ok": c10_err is None,
        "error": c10_err,
    }

    # ------------------------------------------------------------------
    # C11: Availability, uniqueness, and identity of paired inputs + Top-7 CSVs (zero export)
    # ------------------------------------------------------------------
    checkpoints = ctx.load_all_checkpoints()
    outer_ckpts = {
        (str(r["hierarchy"]["family"]), int(r["hierarchy"]["origin"]), int(r["hierarchy"]["seed"])): (k, r)
        for k, r in checkpoints.items()
        if r.get("step") == "outer_eval"
    }
    comp_verified: dict[str, int] = {}
    c11_ok = True
    for fam in ("hprr", "gradient_boosting", "sequential_gru"):
        ok_cnt = 0
        for orig in ctx.outer_origins:
            exp_coh = ctx.get_expected_cohort_sha256(orig)
            n_u = len(ctx.get_cohort(orig).selected_customer_ids)
            for seed in ctx.fit_seeds:
                entry = outer_ckpts.get((fam, int(orig), int(seed)))
                if entry is None:
                    c11_ok = False
                    continue
                k_m, r_m = entry
                res_m = r_m.get("result", {})
                if res_m.get("status") != "TRAINED" or res_m.get("cohort_sha256") != exp_coh:
                    c11_ok = False
                    continue
                arr = ctx.load_working_array(k_m, str(res_m["per_user_metrics_sha256"]))
                if arr.shape[0] != n_u:
                    c11_ok = False
                    continue
                ok_cnt += 1
        comp_verified[fam] = ok_cnt
        if ok_cnt != 9:
            c11_ok = False

    orig_b01_verified = 0
    for orig in ctx.outer_origins:
        exp_coh = ctx.get_expected_cohort_sha256(orig)
        n_u = len(ctx.get_cohort(orig).selected_customer_ids)
        for seed in ctx.fit_seeds:
            orig_b01_loader.load_verified_k5_per_user_matrix(orig, seed, expected_cohort_sha256=exp_coh, expected_n_users=n_u)
            orig_b01_verified += 1
    if orig_b01_verified != 9:
        c11_ok = False

    top7_check = discover_and_verify_top7_sources(
        m07c_runs_dir=m07c_runs_dir,
        m07c_a04_top7_csv=m07c_a04_top7_csv,
        m07c_b03_top7_csv=m07c_b03_top7_csv,
        outer_origins=ctx.outer_origins,
        fit_seeds=ctx.fit_seeds,
        require_all_8_non_b01_families=not synthetic_relax_m06_counts,
    )
    if not top7_check["verified"]:
        c11_ok = False

    checks["c11_paired_comparison_inputs_available_no_export"] = {
        "status": "PASS" if c11_ok else "FAIL",
        "m06_comparator_matrices_verified_out_of_9": comp_verified,
        "original_b01_k5_matrices_verified_out_of_9": orig_b01_verified,
        "top7_sources_uniqueness_and_identity": top7_check,
        "individual_data_exported": False,
    }

    # ------------------------------------------------------------------
    # C12: Deep cryptographic integrity & preservation of historical M06/M07-C/M08-A/cache artifacts
    # ------------------------------------------------------------------
    post_snapshot = build_historical_cryptographic_snapshot(
        primary_run_dir=primary_run_dir,
        primary_cache_dir=primary_cache_dir,
        original_b01_run_dir=original_b01_run_dir,
        original_m08a_runs_dir=original_m08a_runs_dir,
        m07c_a04_top7_csv=m07c_a04_top7_csv,
        m07c_b03_top7_csv=m07c_b03_top7_csv,
        manifest_path=manifest_path,
        code_root=code_root,
    )
    if pre_snapshot_json is not None and pre_snapshot_json.is_file():
        pre_snapshot = json.loads(pre_snapshot_json.read_text(encoding="utf-8"))
        crypto_diff = compare_historical_snapshots(pre_snapshot, post_snapshot)
        pre_post_checked = True
    else:
        crypto_diff = {"all_historical_files_cryptographically_unchanged": False, "reason": "missing_pre_snapshot_json"}
        pre_post_checked = False

    npy_count = len(list(ctx.working_arrays_dir.glob("*.npy")))
    m06_strict_ok = (
        compute_pipeline_code_sha256() == EXPECTED_M06_CODE_SHA256
        and ctx.pipeline_code_sha256 == EXPECTED_M06_CODE_SHA256
        and a01_ok
    )
    if not synthetic_relax_m06_counts:
        m06_strict_ok = (
            m06_strict_ok
            and ctx.pipeline_version == EXPECTED_M06_VERSION
            and ctx.aggregate_sha256 == EXPECTED_M06_AGGREGATE_SHA256
            and len(checkpoints) == EXPECTED_M06_CHECKPOINT_COUNT
            and npy_count == EXPECTED_M06_NPY_COUNT
        )
    if not pre_post_checked:
        c12_status = "INCOMPLETE"
    elif m06_strict_ok and crypto_diff["all_historical_files_cryptographically_unchanged"]:
        c12_status = "PASS"
    else:
        c12_status = "FAIL"

    checks["c12_m06_models_and_artifacts_preserved"] = {
        "status": c12_status,
        "a01_full_integrity_status": a01_report.get("status"),
        "bundle_m06_code_sha256_match": compute_pipeline_code_sha256() == EXPECTED_M06_CODE_SHA256,
        "primary_run_m06_code_sha256_match": ctx.pipeline_code_sha256 == EXPECTED_M06_CODE_SHA256,
        "checkpoint_count": len(checkpoints),
        "working_arrays_npy_count": npy_count,
        "cache_dual_schema_verification": post_snapshot["primary_cache_verified_summary"],
        "cryptographic_pre_post_comparison": crypto_diff,
    }

    # ------------------------------------------------------------------
    # C13: Dual-gate 9-fit lock enforced (strictly WITHOUT invoking CLI unlock flag)
    # ------------------------------------------------------------------
    s02 = Path(__file__).resolve().with_name("02_enset_m12d_run_b01_corrected_9fits.py")
    p_lock_no_verdict = subprocess.run(
        [
            sys.executable, "-B", str(s02),
            "--primary-run-dir", str(primary_run_dir),
            "--original-b01-run-dir", str(original_b01_run_dir),
            "--data-root", str(data_root),
            "--manifest", str(manifest_path),
            "--output-dir", str(out_dir / "_unused_lock_probe_out"),
            "--private-scores-dir", str(out_dir / "_unused_lock_probe_priv"),
            "--preflight-report", str(rep_path),
        ],
        capture_output=True, text=True, check=False,
    )
    cli_requires_complete_verdict = (p_lock_no_verdict.returncode != 0) and ("--complete-verdict" in (p_lock_no_verdict.stderr or ""))

    py_refuses_unlock_false = False
    try:
        validate_m12d_refit_authorization(
            unlock_flag=False,
            authorization_path=tpl_step01_path,
            output_dir=out_dir / "_unused_lock_probe_out",
            private_scores_dir=out_dir / "_unused_lock_probe_priv",
            protected_paths=protected,
            preflight_report_path=rep_path,
            complete_verdict_path=None,
            code_root=code_root,
        )
    except PermissionError:
        py_refuses_unlock_false = True

    py_refuses_step01_only = False
    try:
        validate_m12d_refit_authorization(
            unlock_flag=True,
            authorization_path=tpl_step01_path,
            output_dir=out_dir / "_unused_lock_probe_out",
            private_scores_dir=out_dir / "_unused_lock_probe_priv",
            protected_paths=protected,
            preflight_report_path=rep_path,
            complete_verdict_path=None,
            code_root=code_root,
        )
    except PermissionError:
        py_refuses_step01_only = True

    tpl01_unsigned = (tpl_step01.get("approved") is False) and (tpl_step01.get("sufficient_for_m12e2_unlock") is False)
    c13_ok = cli_requires_complete_verdict and py_refuses_unlock_false and py_refuses_step01_only and tpl01_unsigned
    checks["c13_nine_fit_lock_enforced"] = {
        "status": "PASS" if c13_ok else "FAIL",
        "cli_requires_complete_verdict_arg": cli_requires_complete_verdict,
        "python_gate_refuses_unlock_false": py_refuses_unlock_false,
        "python_gate_refuses_step01_report_alone": py_refuses_step01_only,
        "step01_template_unsigned_and_insufficient": tpl01_unsigned,
        "cli_unlock_flag_used": False,
    }

    # ------------------------------------------------------------------
    # C14: Privacy firewall + final strict verdict (PASS / BLOCKED / INCONCLUSIVE)
    # ------------------------------------------------------------------
    b01_actual_sha = sha256_file(code_root / "src" / "digital_4739767_m7c" / "b01_ownership_gbdt.py")
    m06_actual_sha = compute_pipeline_code_sha256()

    verdict_draft = json_safe(
        {
            "schema_version": "m12e1d-complete-preflight-verdict-v3",
            "mission": "12-E1-D",
            "c12_cache_verifier_version": CACHE_VERIFIER_VERSION,
            "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "santander_model_fits_executed": 0,
            "synthetic_sklearn_compat_smoke_fits_executed": synthetic_smoke_fits,
            "script01_preflight_report_sha256": rep_sha,
            "code_fingerprints": {
                "frozen_m06_code_sha256": m06_actual_sha,
                "corrected_b01_ownership_gbdt_sha256": b01_actual_sha,
            },
            "mandatory_checks_total": len(M12E1_MANDATORY_CHECK_KEYS),
            "checks": checks,
        }
    )

    inmem_violations: list[dict[str, Any]] = []
    for fn, payload in (
        ("M12D_PREFLIGHT_REPORT.json", rep),
        ("M12D_AUTHORIZATION_TEMPLATE.json", tpl_step01),
        ("M12E1_COMPLETE_PREFLIGHT_VERDICT.json", verdict_draft),
    ):
        inmem_violations.extend(scan_export_payload_for_privacy(payload, path_prefix=fn))
        raw_txt = json.dumps(payload, ensure_ascii=False)
        if PATH_LEAK_RE.search(raw_txt):
            inmem_violations.append({"file": fn, "reason": "forbidden_path_or_id_regex_match"})
        leafs: list[str] = []
        _collect_leaf_str_values(payload, leafs)
        hit_tokens = sorted(set(leafs) & raw_tokens_for_privacy)
        if hit_tokens:
            inmem_violations.append({"file": fn, "reason": "raw_category_token_present", "count": len(hit_tokens)})

    c14_ok = len(inmem_violations) == 0
    checks["c14_exportable_results_privacy"] = {
        "status": "PASS" if c14_ok else "FAIL",
        "privacy_violations_count": len(inmem_violations),
        "raw_category_tokens_checked_absent": len(raw_tokens_for_privacy),
    }

    # Strict verdict rule: incomplete -> INCONCLUSIVE, failed -> BLOCKED, all 14 PASS -> PASS
    ordered_statuses = [checks.get(k, {}).get("status", "MISSING") for k in M12E1_MANDATORY_CHECK_KEYS]
    if any(s == "FAIL" for s in ordered_statuses):
        final_verdict = "BLOCKED"
    elif len(checks) != len(M12E1_MANDATORY_CHECK_KEYS) or any(s != "PASS" for s in ordered_statuses):
        final_verdict = "INCONCLUSIVE"
    else:
        final_verdict = "PASS"

    verdict_final = json_safe(
        {
            **verdict_draft,
            "verdict": final_verdict,
            "mandatory_checks_passed": sum(1 for s in ordered_statuses if s == "PASS"),
            "checks": checks,
        }
    )
    atomic_write_json(verdict_path, verdict_final)
    verdict_sha = sha256_file(verdict_path)

    # Emit dual-gate M12E2_AUTHORIZATION_TEMPLATE.json ONLY when final_verdict == PASS (14/14)!
    exportable_names = [
        "M12D_PREFLIGHT_REPORT.json",
        "M12D_AUTHORIZATION_TEMPLATE.json",
        "M12E1_COMPLETE_PREFLIGHT_VERDICT.json",
    ]
    if final_verdict == "PASS":
        m12e2_tpl = build_m12e2_authorization_template(
            preflight_report_sha256=rep_sha,
            complete_verdict_sha256=verdict_sha,
            corrected_b01_sha256=b01_actual_sha,
            frozen_m06_code_sha256=m06_actual_sha,
        )
        atomic_write_json(out_dir / "M12E2_AUTHORIZATION_TEMPLATE.json", m12e2_tpl)
        exportable_names.append("M12E2_AUTHORIZATION_TEMPLATE.json")

    # Disk-level final privacy audit on exact finalized exportable JSON files
    with tempfile.TemporaryDirectory(prefix="m12e1_priv_") as td:
        stage = Path(td)
        for fn in exportable_names:
            shutil.copy2(out_dir / fn, stage / fn)
        priv_audit = audit_export_directory(stage)

    if priv_audit.get("status") != "PASS" or priv_audit.get("violations_count") != 0:
        verdict_final["verdict"] = "BLOCKED"
        verdict_final["checks"]["c14_exportable_results_privacy"]["status"] = "FAIL"
        verdict_final["mandatory_checks_passed"] = sum(
            1 for k in M12E1_MANDATORY_CHECK_KEYS if verdict_final["checks"].get(k, {}).get("status") == "PASS"
        )
        atomic_write_json(verdict_path, verdict_final)
        m12e2_tpl_p = out_dir / "M12E2_AUTHORIZATION_TEMPLATE.json"
        if m12e2_tpl_p.is_file():
            m12e2_tpl_p.unlink()
            exportable_names = [fn for fn in exportable_names if fn != "M12E2_AUTHORIZATION_TEMPLATE.json"]

    priv_audit["extra_inmem_violations_count"] = len(inmem_violations)
    priv_audit["raw_category_tokens_checked_absent"] = len(raw_tokens_for_privacy)
    priv_audit_path = out_dir / "PREFLIGHT_PRIVACY_AUDIT.json"
    atomic_write_json(priv_audit_path, json_safe(priv_audit))

    sums_files = exportable_names + ["PREFLIGHT_PRIVACY_AUDIT.json"]
    sums_lines = [f"{sha256_file(out_dir / fn)}  {fn}" for fn in sums_files]
    atomic_write_text(out_dir / "PREFLIGHT_EXPORT_SHA256SUMS.txt", "\n".join(sums_lines) + "\n")

    post_cache_sum = post_snapshot["primary_cache_verified_summary"]
    return {
        "verdict": verdict_final["verdict"],
        "mandatory_checks_passed": verdict_final["mandatory_checks_passed"],
        "mandatory_checks_total": len(M12E1_MANDATORY_CHECK_KEYS),
        "santander_model_fits_executed": 0,
        "synthetic_sklearn_compat_smoke_fits_executed": synthetic_smoke_fits,
        "c12_cache_verifier_version": CACHE_VERIFIER_VERSION,
        "c12_standard_entries_valid": post_cache_sum["standard_entries_valid"],
        "c12_standard_entries_total": post_cache_sum["standard_entries_total"],
        "c12_intermediate_blocks_valid": post_cache_sum["intermediate_blocks_valid"],
        "c12_intermediate_blocks_total": post_cache_sum["intermediate_blocks_total"],
        "c12_total_real_corruptions_or_errors": post_cache_sum["total_real_corruptions_or_errors"],
        "verdict_sha256": sha256_file(verdict_path),
        "m12e2_authorization_template_emitted": (out_dir / "M12E2_AUTHORIZATION_TEMPLATE.json").is_file(),
        "per_check_status": {k: verdict_final["checks"][k]["status"] for k in M12E1_MANDATORY_CHECK_KEYS},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mission 12-E1-D Script 04 (READ-ONLY, 0 Santander fits): Final 14-point preflight audit"
    )
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--original-b01-run-dir", type=Path, required=True)
    parser.add_argument("--original-m08a-runs-dir", type=Path, default=None)
    parser.add_argument("--m07c-runs-dir", type=Path, default=None)
    parser.add_argument("--m07c-a04-top7-csv", type=Path, default=None)
    parser.add_argument("--m07c-b03-top7-csv", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--pre-snapshot-json", type=Path, default=None)
    parser.add_argument("--snapshot-historical-hashes", action="store_true", help="Capture pre-run cryptographic manifest only.")
    parser.add_argument("--snapshot-out", type=Path, default=None)
    parser.add_argument("--synthetic-relax-m06-counts", action="store_true", help="For synthetic unit tests only.")
    args = parser.parse_args(argv)

    if args.snapshot_historical_hashes:
        if args.snapshot_out is None:
            raise ValueError("--snapshot-out is required with --snapshot-historical-hashes.")
        snap = build_historical_cryptographic_snapshot(
            primary_run_dir=args.primary_run_dir,
            primary_cache_dir=args.primary_cache_dir,
            original_b01_run_dir=args.original_b01_run_dir,
            original_m08a_runs_dir=args.original_m08a_runs_dir,
            m07c_a04_top7_csv=args.m07c_a04_top7_csv,
            m07c_b03_top7_csv=args.m07c_b03_top7_csv,
            manifest_path=args.manifest,
            code_root=ROOT,
        )
        atomic_write_json(args.snapshot_out, snap)
        cs = snap["primary_cache_verified_summary"]
        print(
            json.dumps(
                {
                    "status": "SNAPSHOT_CAPTURED",
                    "c12_cache_verifier_version": CACHE_VERIFIER_VERSION,
                    "primary_run_files": snap["primary_run_files"]["file_count"],
                    "primary_cache_json_files": snap["primary_cache_meta_files"]["file_count"],
                    "primary_cache_standard_entries_valid": cs["standard_entries_valid"],
                    "primary_cache_standard_entries_total": cs["standard_entries_total"],
                    "primary_cache_intermediate_blocks_valid": cs["intermediate_blocks_valid"],
                    "primary_cache_intermediate_blocks_total": cs["intermediate_blocks_total"],
                    "primary_cache_real_corruptions_or_errors": cs["total_real_corruptions_or_errors"],
                    "original_b01_files": snap["original_b01_run_files"]["file_count"],
                },
                indent=2,
            )
        )
        return 0

    if args.output_dir is None:
        raise ValueError("--output-dir is required in full preflight mode.")

    summary = run_complete_m12e1_preflight(
        primary_run_dir=args.primary_run_dir,
        primary_cache_dir=args.primary_cache_dir,
        original_b01_run_dir=args.original_b01_run_dir,
        original_m08a_runs_dir=args.original_m08a_runs_dir,
        m07c_runs_dir=args.m07c_runs_dir,
        m07c_a04_top7_csv=args.m07c_a04_top7_csv,
        m07c_b03_top7_csv=args.m07c_b03_top7_csv,
        data_root=args.data_root,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        pre_snapshot_json=args.pre_snapshot_json,
        code_root=ROOT,
        synthetic_relax_m06_counts=bool(args.synthetic_relax_m06_counts),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
