"""Atomic, integrity-verified, concurrency-safe, strictly quota-bounded persistent scientific cache (OPT-A03).

Security, privacy, and quota contract:
- Stored strictly inside a private run/ENSET cache directory (never exported into audit archives).
- Content-addressed keys include full content digests, origin, policy, catalog, transforms, backend,
  precision, parameters, seed (when relevant), and code signature.
- Every write is atomic (temp file + fsync + os.replace) with a SHA-256 sidecar metadata file.
- Every read verifies sidecar integrity and payload SHA-256; corrupted entries are quarantined within
  a bounded quarantine cap and recomputed cleanly.
- Disk quota (`max_disk_bytes`) accounts for ALL files under `cache_dir` (payloads, `.meta.json`,
  intermediate block/chunk checkpoints, quarantine, marker/lock).
- Oversized entries whose `payload + metadata > max_disk_bytes` are NEVER written (returns `None`,
  increments `oversized_skips`).
- Eviction and write execute atomically inside the same `fcntl.flock` critical section, protecting
  currently pinned/in-use paths from deletion.
- Transient atomic-write headroom: during `os.replace()`, a `.tmp` file up to `entry_size` bytes
  coexists briefly on the filesystem; filesystem free space is checked before writing, and steady-state
  usage under `cache_dir` after any completed write is strictly `<= max_disk_bytes`.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import pickle
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from . import __version__ as PACKAGE_VERSION


CACHE_SCHEMA_VERSION = "0.6.1-opt-b-cache-v2"


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def canonical_cache_key(namespace: str, key_fields: dict[str, Any]) -> str:
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "namespace": str(namespace),
        "fields": key_fields,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json_file(target: Path, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    atomic_write_bytes(target, raw)


def _dir_tree_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return int(total)


class PersistentScientificCache:
    """Disk-backed atomic scientific cache with SHA-256 verification, locking, and strict disk quota."""

    ALLOWED_NAMESPACES: tuple[str, ...] = (
        "bundles",
        "outcomes",
        "auxiliary",
        "als_factors",
        "neighbors",
        "neighbor_blocks",
        "propensities",
        "supervised_pairs",
        "supervised_features",
        "transforms",
    )

    def __init__(
        self,
        cache_dir: Path,
        *,
        max_disk_gib: float = 40.0,
        enabled: bool = True,
        code_signature: str | None = None,
        max_quarantine_ratio: float = 0.10,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        raw_limit = int(float(max_disk_gib) * (1024 ** 3))
        if raw_limit <= 0:
            raise ValueError(f"max_disk_gib must be > 0 (got {max_disk_gib}).")
        self.max_disk_bytes = raw_limit
        self.max_quarantine_bytes = min(64 * 1024 * 1024, max(4096, int(self.max_disk_bytes * float(max_quarantine_ratio))))
        self.enabled = bool(enabled)
        self.code_signature = code_signature or PACKAGE_VERSION
        self._lock_path = self.cache_dir / ".cache_index.lock"
        self._quarantine_dir = self.cache_dir / ".corrupt_quarantine"
        self._thread_lock = threading.RLock()
        self._pinned_paths: set[Path] = set()

        self.hits: int = 0
        self.misses: int = 0
        self.writes: int = 0
        self.evictions: int = 0
        self.oversized_skips: int = 0
        self.quarantine_pruned: int = 0
        self.corrupt_entries_detected: int = 0

        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            marker = self.cache_dir / ".PRIVATE_SCIENTIFIC_CACHE_DO_NOT_EXPORT"
            if not marker.exists():
                atomic_write_json_file(
                    marker,
                    {
                        "warning": "Private scientific cache containing derived model/data artifacts. NEVER include in audit archives.",
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )

    @contextmanager
    def _index_lock(self) -> Iterator[None]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            fh = self._lock_path.open("a+")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                finally:
                    fh.close()

    @contextmanager
    def pin_path(self, path: Path) -> Iterator[None]:
        """Mark a file or block checkpoint directory as actively in use so eviction never removes it."""
        rp = Path(path).resolve()
        with self._thread_lock:
            self._pinned_paths.add(rp)
        in_use_marker = (rp / ".in_use") if rp.is_dir() else None
        if in_use_marker is not None:
            try:
                in_use_marker.write_text(f"{os.getpid()}:{time.time()}\n", encoding="utf-8")
            except OSError:
                pass
        try:
            yield
        finally:
            if in_use_marker is not None:
                try:
                    in_use_marker.unlink()
                except OSError:
                    pass
            with self._thread_lock:
                self._pinned_paths.discard(rp)

    def _is_path_pinned(self, path: Path) -> bool:
        rp = path.resolve()
        for pinned in self._pinned_paths:
            if rp == pinned or pinned in rp.parents or rp in pinned.parents:
                return True
        # Cross-process guard for active block checkpoint directories
        if rp.is_dir():
            marker = rp / ".in_use"
            if marker.is_file():
                try:
                    # Treat fresh (< 1 hour) marker from live process as in-use
                    if (time.time() - marker.stat().st_mtime) < 3600.0:
                        return True
                except OSError:
                    pass
        return False

    def _entry_paths(self, namespace: str, key: str, ext: str) -> tuple[Path, Path]:
        if namespace not in self.ALLOWED_NAMESPACES:
            raise ValueError(f"Unsupported cache namespace: {namespace}")
        ns_dir = self.cache_dir / namespace / key[:2]
        return ns_dir / f"{key}.{ext}", ns_dir / f"{key}.meta.json"

    def make_key(self, namespace: str, key_fields: dict[str, Any]) -> str:
        enriched = dict(key_fields)
        enriched["_code_signature"] = self.code_signature
        return canonical_cache_key(namespace, enriched)

    def _prune_quarantine_locked(self) -> None:
        if not self._quarantine_dir.is_dir():
            return
        files = []
        for p in self._quarantine_dir.rglob("*"):
            if p.is_file():
                try:
                    st = p.stat()
                    files.append((st.st_mtime, st.st_size, p))
                except OSError:
                    pass
        total = sum(sz for _, sz, _ in files)
        if total <= self.max_quarantine_bytes:
            return
        files.sort(key=lambda t: t[0])
        for _, sz, p in files:
            if total <= self.max_quarantine_bytes:
                break
            try:
                p.unlink()
                total -= sz
                self.quarantine_pruned += 1
            except OSError:
                pass

    def _quarantine(self, payload_path: Path, meta_path: Path, reason: str) -> None:
        self.corrupt_entries_detected += 1
        self._quarantine_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        for p in (payload_path, meta_path):
            if p.is_file():
                try:
                    sz = p.stat().st_size
                except OSError:
                    sz = 0
                if sz > self.max_quarantine_bytes:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                else:
                    try:
                        shutil.move(str(p), str(self._quarantine_dir / f"{stamp}_{p.name}"))
                    except OSError:
                        try:
                            p.unlink()
                        except OSError:
                            pass
        rec_path = self._quarantine_dir / f"{stamp}_reason.json"
        try:
            atomic_write_json_file(
                rec_path,
                {
                    "reason": reason,
                    "payload_file": payload_path.name,
                    "detected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
        except OSError:
            pass
        self._prune_quarantine_locked()

    def _list_evictable_items_locked(self) -> list[tuple[float, int, str, list[Path]]]:
        """List all evictable cache items (managed payload+meta pairs and stale intermediate block dirs)."""
        items: list[tuple[float, int, str, list[Path]]] = []
        if not self.cache_dir.is_dir():
            return items
        for ns in self.ALLOWED_NAMESPACES:
            ns_dir = self.cache_dir / ns
            if not ns_dir.is_dir():
                continue
            # 1. Intermediate block/chunk checkpoint directories (blocks_*)
            for child in ns_dir.iterdir():
                if child.is_dir() and child.name.startswith("blocks_"):
                    if self._is_path_pinned(child):
                        continue
                    sz = _dir_tree_size_bytes(child)
                    try:
                        mtime = child.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    items.append((mtime, sz, "block_dir", [child]))
                    continue
                if not child.is_dir():
                    continue
                # 2. Managed 2-char shard directories containing payload + .meta.json
                for meta_p in child.glob("*.meta.json"):
                    try:
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        payload_p = meta_p.parent / meta["payload_filename"]
                        if self._is_path_pinned(payload_p) or self._is_path_pinned(meta_p):
                            continue
                        p_sz = payload_p.stat().st_size if payload_p.is_file() else 0
                        m_sz = meta_p.stat().st_size if meta_p.is_file() else 0
                        atime = float(meta.get("last_accessed_epoch", meta.get("created_epoch", 0.0)))
                        items.append((atime, int(p_sz + m_sz), "entry", [payload_p, meta_p]))
                    except Exception:
                        continue
        return items

    def size_breakdown_bytes(self) -> dict[str, int]:
        """Exact byte accounting of EVERY file under cache_dir (zero uncounted files)."""
        managed_payloads = 0
        metadata_bytes = 0
        intermediate_blocks = 0
        quarantine_bytes = 0
        other_bytes = 0
        if self.cache_dir.is_dir():
            for p in self.cache_dir.rglob("*"):
                if not p.is_file():
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                rel_parts = p.relative_to(self.cache_dir).parts
                if rel_parts and rel_parts[0] == ".corrupt_quarantine":
                    quarantine_bytes += sz
                elif any(part.startswith("blocks_") for part in rel_parts):
                    intermediate_blocks += sz
                elif p.name.endswith(".meta.json"):
                    metadata_bytes += sz
                elif p.suffix in (".pkl", ".npz"):
                    managed_payloads += sz
                else:
                    other_bytes += sz
        total = managed_payloads + metadata_bytes + intermediate_blocks + quarantine_bytes + other_bytes
        return {
            "total_bytes": int(total),
            "managed_payloads_bytes": int(managed_payloads),
            "metadata_bytes": int(metadata_bytes),
            "intermediate_blocks_bytes": int(intermediate_blocks),
            "quarantine_bytes": int(quarantine_bytes),
            "other_bytes": int(other_bytes),
        }

    def total_size_bytes(self) -> int:
        """Exact total bytes of ALL files currently stored under cache_dir."""
        return self.size_breakdown_bytes()["total_bytes"]

    def _enforce_quota_locked(
        self,
        reserve_bytes: int = 0,
        *,
        exclude_paths: set[Path] | None = None,
    ) -> tuple[bool, int]:
        """Evict LRU items under lock until `total_size_bytes + reserve_bytes <= max_disk_bytes`.

        Returns (fits_within_quota, evicted_count).
        """
        excl = {p.resolve() for p in (exclude_paths or set())}
        self._prune_quarantine_locked()
        total = self.total_size_bytes()
        if total + int(reserve_bytes) <= self.max_disk_bytes:
            return True, 0

        items = self._list_evictable_items_locked()
        items.sort(key=lambda t: t[0])  # Oldest access/mtime first
        evicted = 0
        for _, sz, kind, paths in items:
            if total + int(reserve_bytes) <= self.max_disk_bytes:
                break
            if any(p.resolve() in excl for p in paths):
                continue
            if kind == "block_dir":
                for d in paths:
                    shutil.rmtree(d, ignore_errors=True)
            else:
                for p in paths:
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            total = max(0, total - sz)
            evicted += 1
            self.evictions += 1

        # Re-measure exact on-disk total after eviction
        actual_total = self.total_size_bytes()
        if actual_total + int(reserve_bytes) > self.max_disk_bytes and self._quarantine_dir.is_dir():
            # Last resort: clear quarantine files to make room for valid scientific entries
            shutil.rmtree(self._quarantine_dir, ignore_errors=True)
            actual_total = self.total_size_bytes()
        return (actual_total + int(reserve_bytes) <= self.max_disk_bytes), evicted

    def enforce_quota(self, reserve_bytes: int = 0) -> int:
        if not self.enabled:
            return 0
        with self._index_lock():
            _, evicted = self._enforce_quota_locked(reserve_bytes=reserve_bytes)
            return evicted

    def _has_atomic_fs_headroom(self, needed_bytes: int) -> bool:
        try:
            free = shutil.disk_usage(self.cache_dir).free
            return int(free) >= int(needed_bytes)
        except OSError:
            return True

    def can_fit_block_write(self, needed_bytes: int, active_block_dir: Path | None = None) -> bool:
        """Reserve quota for an intermediate block/chunk checkpoint write while pinning active_block_dir."""
        if not self.enabled:
            return True
        if int(needed_bytes) > self.max_disk_bytes:
            self.oversized_skips += 1
            return False
        with self._index_lock():
            excl = {active_block_dir.resolve()} if active_block_dir is not None else set()
            fits, _ = self._enforce_quota_locked(reserve_bytes=int(needed_bytes), exclude_paths=excl)
            if not fits or not self._has_atomic_fs_headroom(int(needed_bytes)):
                self.oversized_skips += 1
                return False
            return True

    def get_pickle(self, namespace: str, key: str) -> tuple[bool, Any]:
        if not self.enabled:
            self.misses += 1
            return False, None
        payload_p, meta_p = self._entry_paths(namespace, key, "pkl")
        with self._index_lock():
            if not payload_p.is_file() or not meta_p.is_file():
                self.misses += 1
                return False, None
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                expected_sha = str(meta["payload_sha256"])
                if meta.get("schema_version") != CACHE_SCHEMA_VERSION or meta.get("key") != key:
                    self._quarantine(payload_p, meta_p, "metadata_schema_or_key_mismatch")
                    self.misses += 1
                    return False, None
                actual_sha = sha256_file_stream(payload_p)
                if actual_sha != expected_sha:
                    self._quarantine(payload_p, meta_p, f"sha256_mismatch:{actual_sha}!={expected_sha}")
                    self.misses += 1
                    return False, None
                obj = pickle.loads(payload_p.read_bytes())
                meta["last_accessed_epoch"] = time.time()
                meta["last_accessed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                atomic_write_json_file(meta_p, meta)
                self.hits += 1
                return True, obj
            except Exception as exc:
                self._quarantine(payload_p, meta_p, f"corrupt_pickle:{type(exc).__name__}:{exc}")
                self.misses += 1
                return False, None

    def _put_raw_entry(
        self,
        namespace: str,
        key: str,
        ext: str,
        raw: bytes,
        provenance: dict[str, Any] | None = None,
    ) -> Path | None:
        payload_p, meta_p = self._entry_paths(namespace, key, ext)
        digest = hashlib.sha256(raw).hexdigest()
        now_ep = time.time()
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ep))
        meta = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "namespace": namespace,
            "key": key,
            "payload_filename": payload_p.name,
            "payload_sha256": digest,
            "size_bytes": len(raw),
            "created_epoch": now_ep,
            "created_at_utc": now_iso,
            "last_accessed_epoch": now_ep,
            "last_accessed_at_utc": now_iso,
            "code_signature": self.code_signature,
            "provenance": provenance or {},
        }
        meta_raw = (json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        entry_total_bytes = len(raw) + len(meta_raw)

        # Single atomic lock spanning size check, LRU eviction, and file replacement (zero TOCTOU race)
        with self._index_lock():
            # Remove any stale previous copy of this same key before checking remaining budget
            for old_p in (payload_p, meta_p):
                if old_p.is_file():
                    try:
                        old_p.unlink()
                    except OSError:
                        pass

            # Hard rejection when single entry + fixed marker/overhead exceeds max_disk_bytes
            if entry_total_bytes > self.max_disk_bytes:
                self.oversized_skips += 1
                return None

            fits, _ = self._enforce_quota_locked(reserve_bytes=entry_total_bytes)
            if not fits or not self._has_atomic_fs_headroom(entry_total_bytes):
                self.oversized_skips += 1
                return None

            atomic_write_bytes(payload_p, raw)
            atomic_write_bytes(meta_p, meta_raw)
            self.writes += 1
            return payload_p

    def put_pickle(self, namespace: str, key: str, obj: Any, provenance: dict[str, Any] | None = None) -> Path | None:
        if not self.enabled:
            return None
        raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        return self._put_raw_entry(namespace, key, "pkl", raw, provenance=provenance)

    def get_arrays(self, namespace: str, key: str) -> tuple[bool, dict[str, np.ndarray] | None]:
        if not self.enabled:
            self.misses += 1
            return False, None
        payload_p, meta_p = self._entry_paths(namespace, key, "npz")
        with self._index_lock():
            if not payload_p.is_file() or not meta_p.is_file():
                self.misses += 1
                return False, None
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                expected_sha = str(meta["payload_sha256"])
                if meta.get("schema_version") != CACHE_SCHEMA_VERSION or meta.get("key") != key:
                    self._quarantine(payload_p, meta_p, "npz_metadata_mismatch")
                    self.misses += 1
                    return False, None
                actual_sha = sha256_file_stream(payload_p)
                if actual_sha != expected_sha:
                    self._quarantine(payload_p, meta_p, f"npz_sha256_mismatch:{actual_sha}!={expected_sha}")
                    self.misses += 1
                    return False, None
                with np.load(payload_p, allow_pickle=False) as npz:
                    out = {name: np.array(npz[name], copy=True) for name in npz.files}
                meta["last_accessed_epoch"] = time.time()
                meta["last_accessed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                atomic_write_json_file(meta_p, meta)
                self.hits += 1
                return True, out
            except Exception as exc:
                self._quarantine(payload_p, meta_p, f"corrupt_npz:{type(exc).__name__}:{exc}")
                self.misses += 1
                return False, None

    def put_arrays(
        self,
        namespace: str,
        key: str,
        arrays: dict[str, np.ndarray],
        provenance: dict[str, Any] | None = None,
    ) -> Path | None:
        if not self.enabled:
            return None
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        raw = buf.getvalue()
        return self._put_raw_entry(namespace, key, "npz", raw, provenance=provenance)

    def block_checkpoint_dir(self, namespace: str, key: str) -> Path:
        if namespace not in self.ALLOWED_NAMESPACES:
            raise ValueError(f"Unsupported cache namespace: {namespace}")
        d = self.cache_dir / namespace / f"blocks_{key[:24]}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def cleanup_block_checkpoint_dir(self, namespace: str, key: str) -> None:
        """Remove completed intermediate block directory after final assembled cache entry is persisted."""
        if not self.enabled:
            return
        d = self.cache_dir / namespace / f"blocks_{key[:24]}"
        with self._index_lock():
            if d.is_dir() and not self._is_path_pinned(d):
                shutil.rmtree(d, ignore_errors=True)

    def stats(self) -> dict[str, Any]:
        total_ops = self.hits + self.misses
        bd = self.size_breakdown_bytes() if self.enabled else {
            "total_bytes": 0,
            "managed_payloads_bytes": 0,
            "metadata_bytes": 0,
            "intermediate_blocks_bytes": 0,
            "quarantine_bytes": 0,
            "other_bytes": 0,
        }
        return {
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(float(self.hits) / float(total_ops), 4) if total_ops > 0 else 0.0,
            "writes": self.writes,
            "evictions": self.evictions,
            "oversized_skips": self.oversized_skips,
            "quarantine_pruned": self.quarantine_pruned,
            "corrupt_entries_detected": self.corrupt_entries_detected,
            "total_size_bytes": bd["total_bytes"],
            "total_size_mib": round(bd["total_bytes"] / (1024 ** 2), 3),
            "size_breakdown_bytes": bd,
            "max_disk_bytes": self.max_disk_bytes,
            "max_disk_gib": round(self.max_disk_bytes / (1024 ** 3), 4),
            "max_quarantine_bytes": self.max_quarantine_bytes,
            "quota_accounting_scope": "all_files_under_cache_dir_including_metadata_blocks_and_quarantine",
            "atomic_write_transient_headroom": "peak_transient_disk_usage_during_os_replace_may_reach_quota_plus_single_entry_size",
        }
