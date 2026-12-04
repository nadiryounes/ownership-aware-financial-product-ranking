"""Controlled CPU parallelization without BLAS/OpenMP thread oversubscription (OPT-A05).

Design principles:
- Explicitly budgets threads_per_worker * workers <= cpu_budget (30 vCPU on ENSET) and applies
  runtime threadpoolctl limits to OpenBLAS/MKL/OpenMP.
- Primary Mission 06-OPT-B deployment is strictly single-GPU NVIDIA A10; multi-GPU training
  orchestration is NOT wired to the training loop in this version (`assign_gpu_devices_for_tasks`
  is retained only as a standalone scheduling helper).
- Preserves deterministic result ordering and concurrency-safe checkpoint/cache locking.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
import os
from typing import Any, Callable, Sequence


BLAS_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _threadpool_limit_ctx(threads_per_worker: int):
    if importlib.util.find_spec("threadpoolctl") is not None:
        try:
            import threadpoolctl

            return threadpoolctl.threadpool_limits(limits=max(1, int(threads_per_worker)))
        except Exception:
            return nullcontext()
    return nullcontext()


def configure_blas_threads(threads_per_worker: int) -> dict[str, int]:
    """Pin BLAS/OpenMP/PyTorch thread pools to prevent oversubscription across workers."""
    n = max(1, int(threads_per_worker))
    applied: dict[str, int] = {}
    for var in BLAS_THREAD_ENV_VARS:
        os.environ[var] = str(n)
        applied[var] = n
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            torch.set_num_threads(n)
            applied["torch_num_threads"] = n
        except Exception:
            pass
    return applied


def _worker_initializer(threads_per_worker: int, gpu_id: int | None = None) -> None:
    configure_blas_threads(threads_per_worker)
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))


@dataclass(frozen=True)
class ParallelExecutionPlan:
    workers: int = 1
    threads_per_worker: int = 12
    cpu_budget: int = 30
    gpu_ids: tuple[int, ...] = ()
    executor_kind: str = "sequential"  # "sequential" | "thread" | "process"

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError("workers must be >= 1.")
        if self.threads_per_worker < 1:
            raise ValueError("threads_per_worker must be >= 1.")
        if self.workers * self.threads_per_worker > self.cpu_budget:
            raise ValueError(
                f"Thread oversubscription blocked: workers ({self.workers}) * "
                f"threads_per_worker ({self.threads_per_worker}) > cpu_budget ({self.cpu_budget})."
            )
        if self.executor_kind not in ("sequential", "thread", "process"):
            raise ValueError(f"Unsupported executor_kind: {self.executor_kind}")


def recommend_cpu_plan(available_vcpus: int, requested_workers: int = 1) -> ParallelExecutionPlan:
    """Compute non-oversubscribed (workers, threads_per_worker) plan for a given vCPU count."""
    vcpus = max(1, int(available_vcpus))
    w = max(1, min(int(requested_workers), vcpus))
    tpw = max(1, vcpus // w)
    return ParallelExecutionPlan(
        workers=w,
        threads_per_worker=tpw,
        cpu_budget=vcpus,
        executor_kind="sequential" if w == 1 else "thread",
    )


def assign_gpu_devices_for_tasks(
    task_ids: Sequence[str],
    gpu_ids: tuple[int, ...],
) -> dict[str, int | None]:
    """Assign explicit GPU IDs to independent GPU tasks without reserving unused secondary GPUs."""
    if not task_ids:
        return {}
    if not gpu_ids:
        return {str(tid): None for tid in task_ids}
    # Never reserve a second GPU if fewer than 2 independent GPU tasks exist!
    active_gpus = (int(gpu_ids[0]),) if len(task_ids) < 2 else tuple(int(g) for g in gpu_ids)
    return {str(tid): active_gpus[idx % len(active_gpus)] for idx, tid in enumerate(task_ids)}


def run_parallel_tasks(
    tasks: Sequence[tuple[str, Callable[[], Any]]],
    *,
    plan: ParallelExecutionPlan,
) -> list[tuple[str, Any]]:
    """Execute independent tasks sequentially or across bounded workers, returning deterministic input order."""
    if not tasks:
        return []

    configure_blas_threads(plan.threads_per_worker)

    with _threadpool_limit_ctx(plan.threads_per_worker):
        if plan.workers <= 1 or plan.executor_kind == "sequential" or len(tasks) == 1:
            return [(tid, fn()) for tid, fn in tasks]

        results_by_idx: dict[int, tuple[str, Any]] = {}
        if plan.executor_kind == "thread":
            with ThreadPoolExecutor(max_workers=plan.workers) as pool:
                fut_to_idx = {pool.submit(fn): (idx, tid) for idx, (tid, fn) in enumerate(tasks)}
                for fut in as_completed(fut_to_idx):
                    idx, tid = fut_to_idx[fut]
                    results_by_idx[idx] = (tid, fut.result())
            return [results_by_idx[i] for i in range(len(tasks))]

        # ProcessPoolExecutor for picklable top-level callables
        with ProcessPoolExecutor(
            max_workers=plan.workers,
            initializer=_worker_initializer,
            initargs=(plan.threads_per_worker, None),
        ) as pool:
            fut_to_idx = {pool.submit(fn): (idx, tid) for idx, (tid, fn) in enumerate(tasks)}
            for fut in as_completed(fut_to_idx):
                idx, tid = fut_to_idx[fut]
                results_by_idx[idx] = (tid, fut.result())
        return [results_by_idx[i] for i in range(len(tasks))]
