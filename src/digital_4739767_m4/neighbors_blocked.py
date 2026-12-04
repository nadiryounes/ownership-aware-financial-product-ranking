"""Exact float64 blocked cosine neighbor search with GPU residency, fast tie-safe top-k,
atomic block checkpointing, and sparse vectorized propensity (Mission 06-OPT, Phase B).

Scientific invariants preserved strictly from Mission 04C/04E:
- Float64 cosine distance precision (TF32 disabled on CUDA).
- Self index masked to +inf BEFORE top-k selection (exact min(k, n_ref - 1) non-self neighbors).
- Zero-norm vectors assigned exact cosine distance 1.0.
- Exact deterministic lexicographic tie-breaking on (distance, index) even under 100% ties.
- Exact catalog ordering and temporal isolation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import NearestNeighbors


from . import __version__ as PACKAGE_VERSION
from .temporal_panel import sha256_csr, sha256_ndarray


class NeighborBlockInterruptedError(RuntimeError):
    """Raised during controlled block-level interruption tests to verify mid-search resume."""


@dataclass(frozen=True)
class BlockedNeighborConfig:
    n_neighbors: int = 50
    exclude_self_before_topk: bool = True  # M04-10 fix: guarantees exact min(k, n_ref - 1) non-self neighbors
    query_block: int = 32
    ref_block: int = 2048
    max_block_memory_bytes: int = 32 * 1024 * 1024
    dtype: Literal["float64", "float32"] = "float64"
    device: Literal["numpy", "cuda"] = "numpy"
    disable_tf32: bool = True
    gpu_resident_ref_budget_bytes: int = 4 * 1024 * 1024 * 1024  # 4 GiB cap for resident ref matrix on 23 GiB A10
    query_group_blocks: int = 8  # Bounded group of q_blocks processed together on non-resident outer-tiled path
    outer_tile_checkpoint_interval: int = 1  # Persist intermediate best-k + r_start every N reference tiles


def auto_tune_neighbor_blocks(
    n_ref: int,
    n_queries: int,
    *,
    device: Literal["numpy", "cuda"] = "numpy",
    dtype: Literal["float64", "float32"] = "float64",
    max_block_memory_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Select high-throughput (query_block, ref_block, max_block_memory_bytes) within memory cap."""
    elem_bytes = 8 if dtype == "float64" else 4
    if max_block_memory_bytes is None:
        max_block_memory_bytes = (512 * 1024 * 1024) if device == "cuda" else (128 * 1024 * 1024)
    if device == "cuda":
        q_target = min(max(64, int(n_queries)), 1024)
        r_target = min(max(256, int(n_ref)), 32768)
    else:
        q_target = min(max(32, int(n_queries)), 256)
        r_target = min(max(512, int(n_ref)), 8192)
    while q_target * r_target * elem_bytes > max_block_memory_bytes:
        if r_target > 512:
            r_target = max(512, r_target // 2)
        elif q_target > 16:
            q_target = max(16, q_target // 2)
        else:
            break
    return int(q_target), int(r_target), int(max_block_memory_bytes)


def l2_normalize_dense(matrix: np.ndarray, dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(matrix, dtype=dtype)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    is_zero = norms.ravel() == 0.0
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return arr / safe_norms, is_zero


class NormalizedReferenceIndex:
    """Reusable L2-normalized reference feature index avoiding repeated normalization & transfers."""

    def __init__(
        self,
        reference_features: np.ndarray | sparse.spmatrix,
        *,
        dtype: Literal["float64", "float32"] = "float64",
    ) -> None:
        self.dtype = dtype
        self.np_dtype = np.float64 if dtype == "float64" else np.float32
        self.n_ref, self.n_features = reference_features.shape
        self.is_sparse = sparse.issparse(reference_features)
        if self.is_sparse:
            ref_csr = reference_features.tocsr().astype(self.np_dtype)
            ref_norms = np.sqrt(np.asarray(ref_csr.multiply(ref_csr).sum(axis=1)).ravel())
            self.ref_zero = ref_norms == 0.0
            inv = np.where(
                ref_norms > 0.0,
                1.0 / np.where(ref_norms > 0.0, ref_norms, 1.0),
                0.0,
            ).astype(self.np_dtype)
            self.ref_normed: np.ndarray | sparse.csr_matrix = (sparse.diags(inv) @ ref_csr).tocsr()
        else:
            self.ref_normed, self.ref_zero = l2_normalize_dense(reference_features, dtype=self.np_dtype)

        self.use_csr_dense_t_cpu = self.is_sparse and (
            int(self.n_features) <= 512 and int(self.n_ref) * int(self.n_features) * (8 if dtype == "float64" else 4) <= 2 * 1024 * 1024 * 1024
        )
        self._content_sha256_cache: str | None = None
        # Lazily cached blocks for CPU reuse across query batches
        self._cpu_r_blocks_cache: dict[int, list[tuple[int, int, Any, np.ndarray]]] = {}
        # Lazily cached dense normalized matrix when needed for GPU residency
        self._dense_normed_cache: np.ndarray | None = None
        # Lazily cached resident GPU tensor when within budget
        self._gpu_ref_tensor: Any = None
        self._gpu_ref_zero_tensor: Any = None
        self._gpu_device_str: str | None = None

    @property
    def content_sha256(self) -> str:
        """Memoized exact SHA-256 of normalized reference matrix + zero-norm mask (OPT-A02)."""
        if self._content_sha256_cache is None:
            mat_sha = sha256_csr(self.ref_normed) if self.is_sparse else sha256_ndarray(self.ref_normed)
            zero_sha = sha256_ndarray(self.ref_zero)
            payload = {
                "n_ref": int(self.n_ref),
                "n_features": int(self.n_features),
                "dtype": str(self.dtype),
                "is_sparse": bool(self.is_sparse),
                "ref_normed_sha256": mat_sha,
                "ref_zero_sha256": zero_sha,
            }
            self._content_sha256_cache = hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode("utf-8")
            ).hexdigest()
        return self._content_sha256_cache

    def get_dense_normed(self) -> np.ndarray:
        if not self.is_sparse:
            return np.ascontiguousarray(self.ref_normed, dtype=self.np_dtype)
        if self._dense_normed_cache is None:
            self._dense_normed_cache = np.ascontiguousarray(self.ref_normed.toarray(), dtype=self.np_dtype)
        return self._dense_normed_cache

    def get_cpu_r_blocks(self, ref_block: int) -> list[tuple[int, int, Any, np.ndarray]]:
        rb = int(ref_block)
        if rb not in self._cpu_r_blocks_cache:
            blocks = []
            for r_start in range(0, self.n_ref, rb):
                r_end = min(self.n_ref, r_start + rb)
                r_zero = self.ref_zero[r_start:r_end]
                if self.use_csr_dense_t_cpu:
                    # (D, R_blk) C-contiguous dense block for row-exact CSR @ dense.T (0.0 ULP subset invariance!)
                    r_obj = np.ascontiguousarray(self.ref_normed[r_start:r_end].toarray().T, dtype=self.np_dtype)
                elif self.is_sparse:
                    r_obj = self.ref_normed[r_start:r_end].T.tocsc()
                else:
                    r_obj = self.ref_normed[r_start:r_end]
                blocks.append((r_start, r_end, r_obj, r_zero))
            self._cpu_r_blocks_cache[rb] = blocks
        return self._cpu_r_blocks_cache[rb]

    def can_fit_gpu_resident(self, budget_bytes: int) -> bool:
        elem_bytes = 8 if self.dtype == "float64" else 4
        return int(self.n_ref) * int(self.n_features) * elem_bytes <= int(budget_bytes)

    def get_gpu_resident(self, device: str = "cuda", budget_bytes: int = 4 * 1024 * 1024 * 1024):
        if not self.can_fit_gpu_resident(budget_bytes):
            return None, None
        if self._gpu_ref_tensor is not None and self._gpu_device_str == device:
            return self._gpu_ref_tensor, self._gpu_ref_zero_tensor
        import torch

        torch_dtype = torch.float64 if self.dtype == "float64" else torch.float32
        dense_ref = self.get_dense_normed()
        self._gpu_ref_tensor = torch.as_tensor(dense_ref, device=device, dtype=torch_dtype).contiguous()
        self._gpu_ref_zero_tensor = torch.as_tensor(self.ref_zero, device=device, dtype=torch.bool).contiguous()
        self._gpu_device_str = device
        return self._gpu_ref_tensor, self._gpu_ref_zero_tensor

    def release_gpu(self) -> None:
        self._gpu_ref_tensor = None
        self._gpu_ref_zero_tensor = None
        self._gpu_device_str = None


def _cpu_tile_topk_exact(
    dist: np.ndarray,
    r_start: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy exact tie-safe top-k extraction on a single (Q_blk, R_blk) distance tile."""
    n_rows, n_cols = dist.shape
    if k <= 0 or n_rows == 0:
        return np.empty((n_rows, 0), dtype=np.float64), np.empty((n_rows, 0), dtype=np.int64)
    if n_cols <= k:
        inds = np.broadcast_to(np.arange(r_start, r_start + n_cols, dtype=np.int64), dist.shape)
        ord_ = np.lexsort((inds, dist), axis=1)[:, :k]
        return np.take_along_axis(dist, ord_, axis=1), np.take_along_axis(inds, ord_, axis=1)

    part_idx = np.argpartition(dist, k - 1, axis=1)
    top_pos = part_idx[:, :k]
    sub_d = np.take_along_axis(dist, top_pos, axis=1)
    kth_vals = sub_d.max(axis=1)
    le_counts = np.count_nonzero(dist <= kth_vals[:, None], axis=1)

    top_i = top_pos + int(r_start)
    ord_k = np.lexsort((top_i, sub_d), axis=1)
    out_d = np.take_along_axis(sub_d, ord_k, axis=1)
    out_i = np.take_along_axis(top_i, ord_k, axis=1)

    tie_rows = np.flatnonzero(le_counts > k)
    for r in tie_rows:
        cand_pos = np.flatnonzero(dist[r] <= kth_vals[r])
        cand_d = dist[r, cand_pos]
        cand_i = cand_pos + int(r_start)
        ord_r = np.lexsort((cand_i, cand_d))[:k]
        out_d[r] = cand_d[ord_r]
        out_i[r] = cand_i[ord_r]
    return out_d, out_i


def _select_topk_deterministic(
    dists: np.ndarray,
    indices: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-safe top-k selection by lexicographic (distance, index)."""
    n_rows, n_cols = dists.shape
    if k <= 0 or n_rows == 0:
        return np.empty((n_rows, 0), dtype=np.float64), np.empty((n_rows, 0), dtype=np.int64)
    if n_cols <= k or n_cols <= 4 * k:
        order = np.lexsort((indices, dists), axis=1)[:, :k]
        return np.take_along_axis(dists, order, axis=1), np.take_along_axis(indices, order, axis=1)

    part_idx = np.argpartition(dists, k - 1, axis=1)
    top_pos = part_idx[:, :k]
    sub_d = np.take_along_axis(dists, top_pos, axis=1)
    sub_i = np.take_along_axis(indices, top_pos, axis=1)
    kth_vals = sub_d.max(axis=1)
    le_counts = np.count_nonzero(dists <= kth_vals[:, None], axis=1)

    ord_k = np.lexsort((sub_i, sub_d), axis=1)
    out_d = np.take_along_axis(sub_d, ord_k, axis=1)
    out_i = np.take_along_axis(sub_i, ord_k, axis=1)

    tie_rows = np.flatnonzero(le_counts > k)
    for r in tie_rows:
        mask = dists[r] <= kth_vals[r]
        cand_d = dists[r, mask]
        cand_i = indices[r, mask]
        ord_r = np.lexsort((cand_i, cand_d))[:k]
        out_d[r] = cand_d[ord_r]
        out_i[r] = cand_i[ord_r]

    return out_d, out_i


def _gpu_tile_topk_exact(
    dist_t: Any,
    r_start: int,
    k_cand: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-safe top-k extraction on GPU before minimal host transfer (Phase B)."""
    import torch

    n_rows, n_cols = dist_t.shape
    if k_cand <= 0 or n_rows == 0:
        return np.empty((n_rows, 0), dtype=np.float64), np.empty((n_rows, 0), dtype=np.int64)
    if n_cols <= k_cand:
        d_np = dist_t.cpu().numpy().astype(np.float64)
        i_np = np.broadcast_to(np.arange(r_start, r_start + n_cols, dtype=np.int64), d_np.shape)
        return _select_topk_deterministic(d_np, i_np, k_cand)

    vals, local_pos = torch.topk(dist_t, k_cand, dim=1, largest=False, sorted=True)
    boundary = vals[:, -1:]
    le_counts = (dist_t <= boundary).sum(dim=1)
    tie_mask = le_counts > k_cand

    vals_np = vals.cpu().numpy().astype(np.float64)
    inds_np = (local_pos.cpu().numpy().astype(np.int64)) + int(r_start)

    if bool(tie_mask.any().item()):
        tie_rows = torch.nonzero(tie_mask, as_tuple=False).squeeze(1).tolist()
        for r in tie_rows:
            bval = boundary[r, 0]
            strict_pos = torch.nonzero(dist_t[r] < bval, as_tuple=False).squeeze(1)
            need = k_cand - int(strict_pos.numel())
            # torch.nonzero is strictly ascending in column index -> exact smallest-index tie breaking!
            eq_pos = torch.nonzero(dist_t[r] == bval, as_tuple=False).squeeze(1)[:need]
            chosen_pos = torch.cat([strict_pos, eq_pos], dim=0)
            chosen_d = dist_t[r, chosen_pos].cpu().numpy().astype(np.float64)
            chosen_i = chosen_pos.cpu().numpy().astype(np.int64) + int(r_start)
            ord_r = np.lexsort((chosen_i, chosen_d))[:k_cand]
            vals_np[r] = chosen_d[ord_r]
            inds_np[r] = chosen_i[ord_r]

    # Canonicalize any ties strictly inside the top-k_cand positions as well
    ord_all = np.lexsort((inds_np, vals_np), axis=1)
    return np.take_along_axis(vals_np, ord_all, axis=1), np.take_along_axis(inds_np, ord_all, axis=1)


def _atomic_save_qblock(
    ckpt_dir: Path,
    block_idx: int,
    signature: str,
    q_idx: np.ndarray,
    d_blk: np.ndarray,
    i_blk: np.ndarray,
    *,
    persistent_cache: Any | None = None,
) -> bool:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ckpt_dir / f"qblock_{block_idx:06d}.npz"
    meta_path = ckpt_dir / f"qblock_{block_idx:06d}.meta.json"
    buf = io.BytesIO()
    np.savez(buf, q_idx=q_idx, d=d_blk, i=i_blk)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()

    meta = {
        "block_idx": int(block_idx),
        "signature": signature,
        "sha256": sha,
        "n_queries": int(len(q_idx)),
        "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_raw = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if persistent_cache is not None and not persistent_cache.can_fit_block_write(
        len(raw) + len(meta_raw), active_block_dir=ckpt_dir
    ):
        return False

    tmp_npz = ckpt_dir / f".qblock_{block_idx:06d}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp_npz.open("wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_npz, npz_path)
    finally:
        if tmp_npz.exists():
            try:
                tmp_npz.unlink()
            except OSError:
                pass

    tmp_meta = ckpt_dir / f".qblock_{block_idx:06d}.meta.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp_meta.open("wb") as fh:
            fh.write(meta_raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_meta, meta_path)
    finally:
        if tmp_meta.exists():
            try:
                tmp_meta.unlink()
            except OSError:
                pass
    return True


def _try_load_qblock(
    ckpt_dir: Path,
    block_idx: int,
    signature: str,
    expected_q_idx: np.ndarray,
    expected_k: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    npz_path = ckpt_dir / f"qblock_{block_idx:06d}.npz"
    meta_path = ckpt_dir / f"qblock_{block_idx:06d}.meta.json"
    if not npz_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("signature") != signature:
            return None
        raw = npz_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta.get("sha256"):
            return None
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            q_saved = npz["q_idx"]
            d_saved = npz["d"]
            i_saved = npz["i"]
            if not np.array_equal(q_saved, expected_q_idx):
                return None
            if d_saved.shape != (len(expected_q_idx), expected_k) or i_saved.shape != (len(expected_q_idx), expected_k):
                return None
            return np.array(d_saved, dtype=np.float64, copy=True), np.array(i_saved, dtype=np.int64, copy=True)
    except Exception:
        return None


def _atomic_save_outer_group_ckpt(
    ckpt_dir: Path,
    group_id: str,
    signature: str,
    group_blocks: list[int],
    next_r_start: int,
    best_d_map: dict[int, np.ndarray],
    best_i_map: dict[int, np.ndarray],
    *,
    persistent_cache: Any | None = None,
) -> bool:
    """Atomically save intermediate outer-tiled best-k state + next_r_start for a bounded query group (OPT-A06)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ckpt_dir / f"outer_grp_{group_id}.npz"
    meta_path = ckpt_dir / f"outer_grp_{group_id}.meta.json"
    arrays: dict[str, np.ndarray] = {"group_blocks": np.asarray(group_blocks, dtype=np.int64)}
    for b_idx in group_blocks:
        arrays[f"d_{b_idx}"] = best_d_map[b_idx]
        arrays[f"i_{b_idx}"] = best_i_map[b_idx]
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    meta = {
        "group_id": group_id,
        "group_blocks": [int(b) for b in group_blocks],
        "next_r_start": int(next_r_start),
        "signature": signature,
        "sha256": sha,
        "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_raw = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if persistent_cache is not None and not persistent_cache.can_fit_block_write(
        len(raw) + len(meta_raw), active_block_dir=ckpt_dir
    ):
        return False

    tmp_npz = ckpt_dir / f".outer_grp_{group_id}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp_npz.open("wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_npz, npz_path)
    finally:
        if tmp_npz.exists():
            try:
                tmp_npz.unlink()
            except OSError:
                pass

    tmp_meta = ckpt_dir / f".outer_grp_{group_id}.meta.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp_meta.open("wb") as fh:
            fh.write(meta_raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_meta, meta_path)
    finally:
        if tmp_meta.exists():
            try:
                tmp_meta.unlink()
            except OSError:
                pass
    return True


def _try_load_outer_group_ckpt(
    ckpt_dir: Path,
    group_id: str,
    signature: str,
    expected_group_blocks: list[int],
    q_ranges: list[tuple[int, int]],
    n_ref: int,
) -> tuple[int, dict[int, np.ndarray], dict[int, np.ndarray]] | None:
    npz_path = ckpt_dir / f"outer_grp_{group_id}.npz"
    meta_path = ckpt_dir / f"outer_grp_{group_id}.meta.json"
    if not npz_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("signature") != signature:
            return None
        if meta.get("group_blocks") != [int(b) for b in expected_group_blocks]:
            return None
        next_r = int(meta.get("next_r_start", -1))
        if next_r <= 0 or next_r > n_ref:
            return None
        raw = npz_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta.get("sha256"):
            return None
        best_d_map: dict[int, np.ndarray] = {}
        best_i_map: dict[int, np.ndarray] = {}
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            if not np.array_equal(npz["group_blocks"], np.asarray(expected_group_blocks, dtype=np.int64)):
                return None
            for b_idx in expected_group_blocks:
                n_rows = q_ranges[b_idx][1] - q_ranges[b_idx][0]
                d_arr = np.array(npz[f"d_{b_idx}"], dtype=np.float64, copy=True)
                i_arr = np.array(npz[f"i_{b_idx}"], dtype=np.int64, copy=True)
                if d_arr.shape[0] != n_rows or i_arr.shape != d_arr.shape:
                    return None
                best_d_map[b_idx] = d_arr
                best_i_map[b_idx] = i_arr
        return next_r, best_d_map, best_i_map
    except Exception:
        return None


def _cleanup_outer_group_ckpt(ckpt_dir: Path, group_id: str) -> None:
    for p in (ckpt_dir / f"outer_grp_{group_id}.npz", ckpt_dir / f"outer_grp_{group_id}.meta.json"):
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass


def blocked_cosine_neighbors(
    reference_features: np.ndarray | sparse.spmatrix,
    query_indices: np.ndarray,
    config: BlockedNeighborConfig = BlockedNeighborConfig(),
    *,
    normalized_index: NormalizedReferenceIndex | None = None,
    block_checkpoint_dir: Path | None = None,
    checkpoint_signature: str | None = None,
    persistent_cache: Any | None = None,
    progress_callback: Callable[[int, int, float, int], None] | None = None,
    interrupt_after_q_blocks: int | None = None,
    interrupt_after_r_tiles: int | None = None,
    _force_outer_tiled_for_test: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact top-k cosine neighbors in bounded memory blocks with content-verified atomic resume."""
    n_ref = normalized_index.n_ref if normalized_index is not None else reference_features.shape[0]
    qs = np.asarray(query_indices, dtype=np.int64)
    if len(qs) == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.int64)
    if np.any((qs < 0) | (qs >= n_ref)):
        raise ValueError("query_indices contains out-of-bounds indices.")

    elem_bytes = 8 if config.dtype == "float64" else 4
    block_bytes = int(config.query_block) * int(config.ref_block) * elem_bytes
    if block_bytes > int(config.max_block_memory_bytes):
        raise MemoryError(
            f"Requested similarity block ({block_bytes} bytes) exceeds "
            f"max_block_memory_bytes ({config.max_block_memory_bytes} bytes)."
        )

    if config.exclude_self_before_topk:
        k_target = min(max(0, n_ref - 1), max(0, int(config.n_neighbors)))
    else:
        k_target = min(n_ref, max(1, int(config.n_neighbors) + 1))

    if k_target == 0:
        return np.empty((len(qs), 0), dtype=np.float64), np.empty((len(qs), 0), dtype=np.int64)

    idx = (
        normalized_index
        if normalized_index is not None and normalized_index.dtype == config.dtype
        else NormalizedReferenceIndex(reference_features, dtype=config.dtype)
    )
    ref_normed = idx.ref_normed
    ref_zero = idx.ref_zero
    is_sparse = idx.is_sparse

    q_ranges = [(s, min(len(qs), s + config.query_block)) for s in range(0, len(qs), config.query_block)]
    n_q_blocks = len(q_ranges)

    # OPT-A02 fix: ALWAYS bind exact normalized reference content SHA-256, backend, precision, and parameters
    sig: str | None = None
    if block_checkpoint_dir is not None:
        sig = hashlib.sha256(
            json.dumps(
                {
                    "caller_signature": checkpoint_signature,
                    "data_content_sha256": idx.content_sha256,
                    "n_ref": int(n_ref),
                    "n_features": int(idx.n_features),
                    "k_target": int(k_target),
                    "exclude_self": bool(config.exclude_self_before_topk),
                    "device": str(config.device),
                    "dtype": str(config.dtype),
                    "disable_tf32": bool(config.disable_tf32),
                    "query_block": int(config.query_block),
                    "ref_block": int(config.ref_block),
                    "query_group_blocks": int(config.query_group_blocks),
                    "qs_sha": hashlib.sha256(qs.tobytes()).hexdigest(),
                    "code_version": PACKAGE_VERSION,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

    torch_mod = None
    torch_dtype = None
    gpu_ref_full = None
    gpu_ref_zero_full = None
    if config.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for blocked_cosine_neighbors but no CUDA device is available.")
        if config.disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = False
        torch_mod = torch
        torch_dtype = torch.float64 if config.dtype == "float64" else torch.float32
        gpu_ref_full, gpu_ref_zero_full = idx.get_gpu_resident(
            device="cuda", budget_bytes=config.gpu_resident_ref_budget_bytes
        )

    # Pre-check which q_blocks are already checkpointed on disk
    all_d: list[np.ndarray | None] = [None] * n_q_blocks
    all_i: list[np.ndarray | None] = [None] * n_q_blocks
    pending_blocks: list[int] = []
    for b_idx, (qs_s, qs_e) in enumerate(q_ranges):
        q_idx = qs[qs_s:qs_e]
        if block_checkpoint_dir is not None and sig is not None:
            loaded = _try_load_qblock(block_checkpoint_dir, b_idx, sig, q_idx, k_target)
            if loaded is not None:
                all_d[b_idx], all_i[b_idx] = loaded
                continue
        pending_blocks.append(b_idx)

    t_start = time.perf_counter()
    computed_now = 0
    r_tiles_computed_now = 0

    if pending_blocks:
        use_outer_tiled = (torch_mod is not None and gpu_ref_full is None) or bool(_force_outer_tiled_for_test)
        if use_outer_tiled:
            # OPT-A06: Non-resident outer-tiled path with bounded query-block groups & atomic per-r_tile resume!
            max_q_blocks_by_mem = max(
                1,
                int(config.max_block_memory_bytes)
                // max(1, int(config.query_block) * max(1, idx.n_features) * elem_bytes),
            )
            group_size = max(1, min(int(config.query_group_blocks), max_q_blocks_by_mem))
            ckpt_interval = max(1, int(config.outer_tile_checkpoint_interval))
            cpu_r_blocks = None if torch_mod is not None else idx.get_cpu_r_blocks(config.ref_block)

            for g_start in range(0, len(pending_blocks), group_size):
                group_blocks = pending_blocks[g_start : g_start + group_size]
                group_id = f"{group_blocks[0]:06d}_{group_blocks[-1]:06d}"

                resume_r_start = 0
                best_d_map: dict[int, np.ndarray] = {
                    b_idx: np.empty((q_ranges[b_idx][1] - q_ranges[b_idx][0], 0), dtype=np.float64)
                    for b_idx in group_blocks
                }
                best_i_map: dict[int, np.ndarray] = {
                    b_idx: np.empty((q_ranges[b_idx][1] - q_ranges[b_idx][0], 0), dtype=np.int64)
                    for b_idx in group_blocks
                }

                if block_checkpoint_dir is not None and sig is not None:
                    resumed = _try_load_outer_group_ckpt(
                        block_checkpoint_dir, group_id, sig, group_blocks, q_ranges, n_ref
                    )
                    if resumed is not None:
                        resume_r_start, best_d_map, best_i_map = resumed

                q_dev_cache: dict[int, tuple[Any, Any, np.ndarray]] = {}
                if torch_mod is not None:
                    for b_idx in group_blocks:
                        qs_s, qs_e = q_ranges[b_idx]
                        q_idx = qs[qs_s:qs_e]
                        qb = ref_normed[q_idx].toarray() if is_sparse else ref_normed[q_idx]
                        q_dev_cache[b_idx] = (
                            torch_mod.as_tensor(qb, device="cuda", dtype=torch_dtype),
                            torch_mod.as_tensor(ref_zero[q_idx], device="cuda", dtype=torch_mod.bool),
                            q_idx,
                        )
                else:
                    for b_idx in group_blocks:
                        qs_s, qs_e = q_ranges[b_idx]
                        q_idx = qs[qs_s:qs_e]
                        q_obj = ref_normed[q_idx]
                        q_dev_cache[b_idx] = (q_obj, ref_zero[q_idx], q_idx)

                r_tiles = (
                    [(rs, min(n_ref, rs + config.ref_block), None, None) for rs in range(0, n_ref, config.ref_block)]
                    if torch_mod is not None
                    else cpu_r_blocks
                )
                tiles_since_ckpt = 0
                for r_start, r_end, r_obj, r_zero in r_tiles:
                    if r_end <= resume_r_start:
                        continue
                    if interrupt_after_r_tiles is not None and r_tiles_computed_now >= int(interrupt_after_r_tiles):
                        raise NeighborBlockInterruptedError(
                            f"Controlled interruption after {r_tiles_computed_now} fresh outer r_tiles "
                            f"(group={group_id}, next_r_start={r_start})."
                        )

                    if torch_mod is not None:
                        r_block = ref_normed[r_start:r_end].toarray() if is_sparse else ref_normed[r_start:r_end]
                        r_dev = torch_mod.as_tensor(r_block, device="cuda", dtype=torch_dtype)
                        r_zero_t = torch_mod.as_tensor(ref_zero[r_start:r_end], device="cuda", dtype=torch_mod.bool)
                        for b_idx in group_blocks:
                            q_dev, q_zero_t, q_idx = q_dev_cache[b_idx]
                            dot_t = q_dev @ r_dev.T
                            dist_t = torch_mod.clamp(1.0 - dot_t, 0.0, 2.0)
                            if config.dtype == "float64":
                                dist_t = torch_mod.where(dist_t < 1e-15, torch_mod.zeros_like(dist_t), dist_t)
                            if bool(q_zero_t.any().item()):
                                dist_t[q_zero_t, :] = 1.0
                            if bool(r_zero_t.any().item()):
                                dist_t[:, r_zero_t] = 1.0
                            if config.exclude_self_before_topk:
                                in_blk = (q_idx >= r_start) & (q_idx < r_end)
                                if in_blk.any():
                                    rows_l = torch_mod.as_tensor(np.flatnonzero(in_blk), device="cuda", dtype=torch_mod.long)
                                    cols_l = torch_mod.as_tensor(q_idx[in_blk] - r_start, device="cuda", dtype=torch_mod.long)
                                    dist_t[rows_l, cols_l] = float("inf")
                            tile_d, tile_i = _gpu_tile_topk_exact(dist_t, r_start, min(k_target, r_end - r_start))
                            if best_d_map[b_idx].shape[1] == 0:
                                best_d_map[b_idx], best_i_map[b_idx] = tile_d, tile_i
                            else:
                                merged_d = np.concatenate([best_d_map[b_idx], tile_d], axis=1)
                                merged_i = np.concatenate([best_i_map[b_idx], tile_i], axis=1)
                                best_d_map[b_idx], best_i_map[b_idx] = _select_topk_deterministic(
                                    merged_d, merged_i, min(k_target, merged_d.shape[1])
                                )
                        del r_dev, r_zero_t
                    else:
                        for b_idx in group_blocks:
                            q_obj, q_zero, q_idx = q_dev_cache[b_idx]
                            if idx.use_csr_dense_t_cpu:
                                dot = np.asarray(q_obj @ r_obj, dtype=np.float64)
                            elif is_sparse:
                                dot = (q_obj @ r_obj).toarray().astype(np.float64)
                            else:
                                q_mm = np.vstack([q_obj, q_obj]) if q_obj.shape[0] == 1 else q_obj
                                r_mm = np.vstack([r_obj, r_obj]) if r_obj.shape[0] == 1 else r_obj
                                dot = (q_mm @ r_mm.T)[: q_obj.shape[0], : r_obj.shape[0]].astype(np.float64)
                            dist = np.clip(1.0 - dot, 0.0, 2.0)
                            if config.dtype == "float64":
                                dist[dist < 1e-15] = 0.0
                            if q_zero.any():
                                dist[q_zero, :] = 1.0
                            if r_zero.any():
                                dist[:, r_zero] = 1.0
                            if config.exclude_self_before_topk:
                                in_blk = (q_idx >= r_start) & (q_idx < r_end)
                                if in_blk.any():
                                    dist[np.flatnonzero(in_blk), q_idx[in_blk] - r_start] = np.inf
                            tile_d, tile_i = _cpu_tile_topk_exact(dist, r_start, min(k_target, r_end - r_start))
                            if best_d_map[b_idx].shape[1] == 0:
                                best_d_map[b_idx], best_i_map[b_idx] = tile_d, tile_i
                            else:
                                merged_d = np.concatenate([best_d_map[b_idx], tile_d], axis=1)
                                merged_i = np.concatenate([best_i_map[b_idx], tile_i], axis=1)
                                best_d_map[b_idx], best_i_map[b_idx] = _select_topk_deterministic(
                                    merged_d, merged_i, min(k_target, merged_d.shape[1])
                                )

                    r_tiles_computed_now += 1
                    tiles_since_ckpt += 1
                    if (
                        block_checkpoint_dir is not None
                        and sig is not None
                        and r_end < n_ref
                        and tiles_since_ckpt >= ckpt_interval
                    ):
                        _atomic_save_outer_group_ckpt(
                            block_checkpoint_dir,
                            group_id,
                            sig,
                            group_blocks,
                            r_end,
                            best_d_map,
                            best_i_map,
                            persistent_cache=persistent_cache,
                        )
                        tiles_since_ckpt = 0

                q_dev_cache.clear()
                for b_idx in group_blocks:
                    qs_s, qs_e = q_ranges[b_idx]
                    q_idx = qs[qs_s:qs_e]
                    all_d[b_idx], all_i[b_idx] = best_d_map[b_idx], best_i_map[b_idx]
                    if block_checkpoint_dir is not None and sig is not None:
                        _atomic_save_qblock(
                            block_checkpoint_dir,
                            b_idx,
                            sig,
                            q_idx,
                            all_d[b_idx],
                            all_i[b_idx],
                            persistent_cache=persistent_cache,
                        )
                    computed_now += 1
                    if progress_callback is not None:
                        done_blocks = n_q_blocks - len(pending_blocks) + computed_now
                        progress_callback(done_blocks, n_q_blocks, time.perf_counter() - t_start, len(q_idx))
                if block_checkpoint_dir is not None:
                    _cleanup_outer_group_ckpt(block_checkpoint_dir, group_id)
                if interrupt_after_q_blocks is not None and computed_now >= int(interrupt_after_q_blocks) and (g_start + group_size) < len(pending_blocks):
                    raise NeighborBlockInterruptedError(
                        f"Controlled interruption after {computed_now} fresh neighbor q_blocks (total blocks={n_q_blocks})."
                    )
        else:
            # Resident CUDA path OR optimized CPU path with pre-sliced r_blocks & per-q_block atomic checkpointing
            cpu_r_blocks = None if torch_mod is not None else idx.get_cpu_r_blocks(config.ref_block)
            for b_idx in pending_blocks:
                if interrupt_after_q_blocks is not None and computed_now >= int(interrupt_after_q_blocks):
                    raise NeighborBlockInterruptedError(
                        f"Controlled interruption after {computed_now} fresh neighbor q_blocks (total blocks={n_q_blocks})."
                    )
                qs_s, qs_e = q_ranges[b_idx]
                q_idx = qs[qs_s:qs_e]
                q_zero = ref_zero[q_idx]
                best_d = np.empty((len(q_idx), 0), dtype=np.float64)
                best_i = np.empty((len(q_idx), 0), dtype=np.int64)

                if torch_mod is not None:
                    q_idx_t = torch_mod.as_tensor(q_idx, device="cuda", dtype=torch_mod.long)
                    q_dev = gpu_ref_full[q_idx_t]
                    q_zero_t = gpu_ref_zero_full[q_idx_t]
                    for r_start in range(0, n_ref, config.ref_block):
                        r_end = min(n_ref, r_start + config.ref_block)
                        r_dev = gpu_ref_full[r_start:r_end]
                        r_zero_t = gpu_ref_zero_full[r_start:r_end]
                        dot_t = q_dev @ r_dev.T
                        dist_t = torch_mod.clamp(1.0 - dot_t, 0.0, 2.0)
                        if config.dtype == "float64":
                            dist_t = torch_mod.where(dist_t < 1e-15, torch_mod.zeros_like(dist_t), dist_t)
                        if bool(q_zero_t.any().item()):
                            dist_t[q_zero_t, :] = 1.0
                        if bool(r_zero_t.any().item()):
                            dist_t[:, r_zero_t] = 1.0
                        if config.exclude_self_before_topk:
                            in_blk = (q_idx >= r_start) & (q_idx < r_end)
                            if in_blk.any():
                                rows_l = torch_mod.as_tensor(np.flatnonzero(in_blk), device="cuda", dtype=torch_mod.long)
                                cols_l = torch_mod.as_tensor(q_idx[in_blk] - r_start, device="cuda", dtype=torch_mod.long)
                                dist_t[rows_l, cols_l] = float("inf")
                        tile_d, tile_i = _gpu_tile_topk_exact(dist_t, r_start, min(k_target, r_end - r_start))
                        if best_d.shape[1] == 0:
                            best_d, best_i = tile_d, tile_i
                        else:
                            merged_d = np.concatenate([best_d, tile_d], axis=1)
                            merged_i = np.concatenate([best_i, tile_i], axis=1)
                            best_d, best_i = _select_topk_deterministic(
                                merged_d, merged_i, min(k_target, merged_d.shape[1])
                            )
                else:
                    q_csr = ref_normed[q_idx] if is_sparse else None
                    q_block = None if is_sparse else ref_normed[q_idx]
                    for r_start, r_end, r_obj, r_zero in cpu_r_blocks:
                        if idx.use_csr_dense_t_cpu:
                            dot = np.asarray(q_csr @ r_obj, dtype=np.float64)
                        elif is_sparse:
                            dot = (q_csr @ r_obj).toarray().astype(np.float64)
                        else:
                            q_mm = np.vstack([q_block, q_block]) if q_block.shape[0] == 1 else q_block
                            r_mm = np.vstack([r_obj, r_obj]) if r_obj.shape[0] == 1 else r_obj
                            dot = (q_mm @ r_mm.T)[: q_block.shape[0], : r_obj.shape[0]].astype(np.float64)

                        dist = np.clip(1.0 - dot, 0.0, 2.0)
                        if config.dtype == "float64":
                            dist[dist < 1e-15] = 0.0
                        if q_zero.any():
                            dist[q_zero, :] = 1.0
                        if r_zero.any():
                            dist[:, r_zero] = 1.0

                        if config.exclude_self_before_topk:
                            in_blk = (q_idx >= r_start) & (q_idx < r_end)
                            if in_blk.any():
                                dist[np.flatnonzero(in_blk), q_idx[in_blk] - r_start] = np.inf

                        tile_d, tile_i = _cpu_tile_topk_exact(dist, r_start, min(k_target, r_end - r_start))
                        if best_d.shape[1] == 0:
                            best_d, best_i = tile_d, tile_i
                        else:
                            merged_d = np.concatenate([best_d, tile_d], axis=1)
                            merged_i = np.concatenate([best_i, tile_i], axis=1)
                            best_d, best_i = _select_topk_deterministic(
                                merged_d, merged_i, min(k_target, merged_d.shape[1])
                            )

                all_d[b_idx] = best_d
                all_i[b_idx] = best_i
                if block_checkpoint_dir is not None and sig is not None:
                    _atomic_save_qblock(
                        block_checkpoint_dir,
                        b_idx,
                        sig,
                        q_idx,
                        best_d,
                        best_i,
                        persistent_cache=persistent_cache,
                    )
                computed_now += 1
                if progress_callback is not None:
                    done_blocks = n_q_blocks - len(pending_blocks) + computed_now
                    progress_callback(done_blocks, n_q_blocks, time.perf_counter() - t_start, len(q_idx))

    d_out = np.concatenate(all_d, axis=0)
    i_out = np.concatenate(all_i, axis=0)
    if config.exclude_self_before_topk and not np.isfinite(d_out).all():
        raise AssertionError("Non-finite distance leaked into top-k non-self neighbors.")
    return d_out, i_out


def propensity_from_neighbors(
    distances: np.ndarray,
    indices: np.ndarray,
    query_indices: np.ndarray,
    train_matrix: sparse.csr_matrix | np.ndarray,
    exclude_self: bool = True,
    max_neighbors: int | None = None,
) -> np.ndarray:
    """Compute vectorized demographic neighbor propensity without densifying full train_matrix (Phase B)."""
    n_q = len(query_indices)
    if sparse.issparse(train_matrix):
        t_csr = train_matrix.tocsr().astype(np.float64)
        n_ref, n_items = t_csr.shape
        global_counts = np.asarray(t_csr.sum(axis=0)).ravel().astype(np.float64)
        # Non-zero indicator matrix for exact np.any(sub) parity even if train_matrix has arbitrary signs
        nz_csr = sparse.csr_matrix(
            (np.ones(t_csr.nnz, dtype=np.float64), t_csr.indices.copy(), t_csr.indptr.copy()),
            shape=t_csr.shape,
        )
    else:
        t_arr = np.asarray(train_matrix, dtype=np.float64)
        n_ref, n_items = t_arr.shape
        global_counts = t_arr.sum(axis=0)
        t_csr = sparse.csr_matrix(t_arr)
        nz_csr = sparse.csr_matrix((t_arr != 0.0).astype(np.float64))

    global_scores = global_counts / max(1.0, float(global_counts.max()))
    if n_q == 0:
        return np.empty((0, n_items), dtype=np.float64)

    d_arr = np.asarray(distances, dtype=np.float64)
    i_arr = np.asarray(indices, dtype=np.int64)
    q_arr = np.asarray(query_indices, dtype=np.int64)

    # Fast vectorized path when every row keeps valid entries cleanly
    keep_mask = np.isfinite(d_arr)
    if exclude_self:
        keep_mask = keep_mask & (i_arr != q_arr[:, None])

    if max_neighbors is not None:
        m_cap = int(max_neighbors)
        # Keep only the first m_cap True positions per row (exact match to d_use[:max_neighbors])
        rank_in_row = np.cumsum(keep_mask, axis=1)
        keep_mask = keep_mask & (rank_in_row <= m_cap)

    out = np.empty((n_q, n_items), dtype=np.float64)
    chunk_size = 4096
    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        sub_mask = keep_mask[start:end]
        sub_d = d_arr[start:end]
        sub_i = i_arr[start:end]
        n_c = end - start

        rows_nz, cols_nz = np.nonzero(sub_mask)
        if len(rows_nz) == 0:
            out[start:end] = global_scores
            continue

        nbr_ids = sub_i[rows_nz, cols_nz]
        weights = 1.0 / (1.0 + sub_d[rows_nz, cols_nz])

        w_csr = sparse.csr_matrix((weights, (rows_nz, nbr_ids)), shape=(n_c, n_ref), dtype=np.float64)
        raw = (w_csr @ t_csr).toarray()

        m_csr = sparse.csr_matrix(
            (np.ones(len(rows_nz), dtype=np.float64), (rows_nz, nbr_ids)),
            shape=(n_c, n_ref),
            dtype=np.float64,
        )
        has_any_nbr = sub_mask.any(axis=1)
        has_any_inter = np.asarray((m_csr @ nz_csr).sum(axis=1)).ravel() > 0.0
        valid_row = has_any_nbr & has_any_inter

        row_max = np.maximum(1.0, raw.max(axis=1))
        chunk_out = raw / row_max[:, None]
        if not valid_row.all():
            chunk_out[~valid_row] = global_scores
        out[start:end] = chunk_out

    return out


def compare_neighbor_implementations(
    features: np.ndarray,
    query_indices: np.ndarray,
    train_matrix: np.ndarray,
    owned_mask: np.ndarray,
    categories: np.ndarray,
    n_neighbors: int = 50,
    run_cuda: bool = False,
    dtype: Literal["float64", "float32"] = "float64",
) -> dict:
    cfg_cpu = BlockedNeighborConfig(
        n_neighbors=n_neighbors,
        exclude_self_before_topk=True,
        query_block=16,
        ref_block=256,
        dtype=dtype,
        device="numpy",
    )
    t0 = time.perf_counter()
    d_cpu, i_cpu = blocked_cosine_neighbors(features, query_indices, cfg_cpu)
    cpu_sec = time.perf_counter() - t0

    # Independent dense oracle masking self to +inf before top-k
    dense_d = cosine_distances(features[query_indices], features)
    for r_i, q_u in enumerate(query_indices):
        dense_d[r_i, int(q_u)] = np.inf
    all_idx = np.broadcast_to(np.arange(len(features), dtype=np.int64), dense_d.shape)
    k_eff = min(max(0, len(features) - 1), n_neighbors)
    d_oracle, i_oracle = _select_topk_deterministic(dense_d, all_idx, k_eff)

    # Historical sklearn brute-force reference
    k_hist = min(len(features), n_neighbors + 1)
    nn_hist = NearestNeighbors(n_neighbors=k_hist, metric="cosine", algorithm="brute")
    nn_hist.fit(sparse.csr_matrix(features.astype(np.float32)))
    d_hist, i_hist = nn_hist.kneighbors(sparse.csr_matrix(features[query_indices].astype(np.float32)))

    s_cpu = propensity_from_neighbors(d_cpu, i_cpu, query_indices, train_matrix, exclude_self=True, max_neighbors=n_neighbors)
    s_hist = propensity_from_neighbors(d_hist, i_hist, query_indices, train_matrix, exclude_self=True)

    def _top5(scores: np.ndarray) -> list[list[int]]:
        lists = []
        for s_row, own_row in zip(scores, owned_mask):
            cands = np.flatnonzero(~own_row)
            ranked = cands[np.lexsort((cands, -s_row[cands]))]
            lists.append(ranked[:5].astype(int).tolist())
        return lists

    lists_cpu = _top5(s_cpu)
    lists_hist = _top5(s_hist)

    tol = 1e-10 if dtype == "float64" else 1e-5
    oracle_err = float(np.max(np.abs(d_cpu - d_oracle))) if k_eff > 0 else 0.0
    oracle_order_eq = bool(np.array_equal(i_cpu, i_oracle))
    exact_k_met = bool(i_cpu.shape[1] == k_eff and not any(int(q_u) in set(row.tolist()) for q_u, row in zip(query_indices, i_cpu)))

    report = {
        "dtype": dtype,
        "cpu_seconds": cpu_sec,
        "exact_k_neighbors_verified": exact_k_met,
        "cpu_vs_oracle_distance_max_error": oracle_err,
        "cpu_vs_oracle_neighbor_order_equal": oracle_order_eq,
        "cpu_vs_historical_sklearn": {
            "neighbor_sets_differ_rows": int(
                sum(
                    set(a.tolist()) != set(int(x) for x in b.tolist() if int(x) != int(q_u))
                    for a, b, q_u in zip(i_cpu, i_hist, query_indices)
                )
            ),
            "propensity_max_error": float(np.max(np.abs(s_cpu - s_hist))),
            "final_top5_lists_differ_rows": int(sum(a != b for a, b in zip(lists_cpu, lists_hist))),
            "classification": "REVISED_VARIANT_NOT_HISTORICAL_EQUIVALENT",
        },
        "cuda_status": "NOT EXECUTED",
        "gate_pass": bool(exact_k_met and oracle_err <= tol and (oracle_order_eq if dtype == "float64" else True)),
    }

    if run_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        cfg_gpu = BlockedNeighborConfig(
            n_neighbors=n_neighbors,
            exclude_self_before_topk=True,
            query_block=16,
            ref_block=256,
            dtype=dtype,
            device="cuda",
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        d_gpu, i_gpu = blocked_cosine_neighbors(features, query_indices, cfg_gpu)
        torch.cuda.synchronize()
        gpu_sec = time.perf_counter() - t0
        s_gpu = propensity_from_neighbors(d_gpu, i_gpu, query_indices, train_matrix, exclude_self=True, max_neighbors=n_neighbors)
        lists_gpu = _top5(s_gpu)
        gpu_d_err = float(np.max(np.abs(d_gpu - d_cpu))) if k_eff > 0 else 0.0
        gpu_s_err = float(np.max(np.abs(s_gpu - s_cpu)))
        gpu_order_eq = bool(np.array_equal(i_gpu, i_cpu))
        gpu_lists_eq = lists_gpu == lists_cpu
        gpu_ok = gpu_d_err <= tol and gpu_s_err <= tol and gpu_order_eq and gpu_lists_eq
        report.update(
            {
                "cuda_status": "PASS" if gpu_ok else "FAIL",
                "cuda_seconds": gpu_sec,
                "cuda_vs_cpu_distance_max_error": gpu_d_err,
                "cuda_vs_cpu_neighbor_order_equal": gpu_order_eq,
                "cuda_vs_cpu_score_max_error": gpu_s_err,
                "cuda_vs_cpu_final_lists_equal": gpu_lists_eq,
            }
        )
        report["gate_pass"] = bool(report["gate_pass"] and gpu_ok)

    return report
