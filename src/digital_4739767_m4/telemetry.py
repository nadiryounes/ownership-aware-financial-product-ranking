"""Real-time terminal progress and persistent JSONL telemetry for long operations (Phase H).

Strictly passive observability of real scientific computations; never generates artificial
GPU load, synthetic user input, or any inactivity-bypass mechanism.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any


def get_process_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    raw_bytes = int(usage) if platform.system() == "Darwin" else int(usage * 1024)
    return round(raw_bytes / (1024 ** 2), 2)


def get_cuda_vram_mib() -> float | None:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not hasattr(torch, "cuda") or not torch.cuda.is_initialized():
            return None
        return round(float(torch.cuda.memory_allocated(0)) / (1024 ** 2), 2)
    except Exception:
        return None


class ProgressTelemetryTracker:
    """Thread/process-safe persistent JSONL telemetry and clean stderr progress display."""

    def __init__(
        self,
        log_path: Path | None = None,
        *,
        emit_terminal: bool = True,
        min_terminal_interval_sec: float = 0.0,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.emit_terminal = bool(emit_terminal)
        self.min_terminal_interval_sec = float(min_terminal_interval_sec)
        self._lock = threading.Lock()
        self._last_terminal_ts = 0.0
        self.events_emitted: int = 0

    def emit(
        self,
        *,
        substep: str,
        family: str | None = None,
        configuration_id: str | None = None,
        origin_date: int | str | None = None,
        seed: int | None = None,
        blocks_completed: int | None = None,
        blocks_total: int | None = None,
        elapsed_seconds: float | None = None,
        throughput_per_sec: float | None = None,
        cache_hits: int | None = None,
        cache_misses: int | None = None,
        extra: dict[str, Any] | None = None,
        force_terminal: bool = False,
    ) -> dict[str, Any]:
        hit_rate: float | None = None
        if cache_hits is not None and cache_misses is not None:
            total = int(cache_hits) + int(cache_misses)
            hit_rate = round(float(cache_hits) / float(total), 4) if total > 0 else 0.0

        rec: dict[str, Any] = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(),
            "family": family,
            "configuration_id": configuration_id,
            "origin_date": origin_date,
            "seed": seed,
            "substep": substep,
            "blocks_completed": blocks_completed,
            "blocks_total": blocks_total,
            "elapsed_seconds": round(float(elapsed_seconds), 4) if elapsed_seconds is not None else None,
            "throughput_per_sec": round(float(throughput_per_sec), 2) if throughput_per_sec is not None else None,
            "rss_mib": get_process_rss_mib(),
            "vram_mib": get_cuda_vram_mib(),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_rate": hit_rate,
        }
        if extra:
            rec["extra"] = extra

        with self._lock:
            self.events_emitted += 1
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()

            now = time.monotonic()
            if self.emit_terminal and (force_terminal or (now - self._last_terminal_ts) >= self.min_terminal_interval_sec):
                self._last_terminal_ts = now
                blk = (
                    f" blocks={blocks_completed}/{blocks_total}"
                    if blocks_completed is not None and blocks_total is not None
                    else ""
                )
                el = f" elapsed={rec['elapsed_seconds']}s" if rec["elapsed_seconds"] is not None else ""
                tp = f" rate={rec['throughput_per_sec']}/s" if rec["throughput_per_sec"] is not None else ""
                vr = f" vram={rec['vram_mib']}MiB" if rec["vram_mib"] is not None else ""
                ch = f" cache_hit={hit_rate:.1%}" if hit_rate is not None else ""
                line = (
                    f"[{rec['timestamp_utc']}] fam={family or '-'} cfg={configuration_id or '-'} "
                    f"orig={origin_date or '-'} seed={seed if seed is not None else '-'} "
                    f"substep={substep}{blk}{el}{tp} rss={rec['rss_mib']}MiB{vr}{ch}"
                )
                print(line, file=sys.stderr, flush=True)
        return rec
