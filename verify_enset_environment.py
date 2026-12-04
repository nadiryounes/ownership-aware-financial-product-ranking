#!/usr/bin/env python3
"""Inspect and verify an ENSET Python environment (repro or gpu) with CUDA equivalence check.

Read-only inspection: never installs packages and never reads real Santander data.
IMPORTANT (M04D-02): This script produces ONLY an environment/GPU verification report
(receipt_type='environment_gpu_check_only', authorizes_scientific_training=False).
It CANNOT by itself unlock Mission 06 scientific training; use
scripts/consolidate_mission_05_receipt.py after all Mission 05 steps pass and human
authorization is recorded.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from digital_4739767_m4 import __version__ as PACKAGE_VERSION
from digital_4739767_m4.orchestrator import compute_pipeline_code_sha256, detect_system_memory_limits


def verify(kind: str, expected_prefix: Path) -> dict:
    checks: dict[str, bool] = {
        "linux": platform.system() == "Linux",
        "python_3_12": sys.version_info[:2] == (3, 12),
        "isolated_venv": sys.prefix != sys.base_prefix,
        "expected_prefix": Path(sys.prefix).resolve() == expected_prefix.resolve(),
    }

    packages: dict[str, str] = {}
    req_path = HERE / "requirements-repro.txt"
    for line in req_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==")
        installed = metadata.version(name)
        packages[name] = installed
        checks[f"version_{name}"] = installed == version

    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neighbors import NearestNeighbors

    a = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    d, i = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute").fit(sp.csr_matrix(a)).kneighbors(
        sp.csr_matrix(a[:1])
    )
    checks["synthetic_sparse_cosine"] = int(i[0, 0]) == 0 and abs(float(d[0, 0])) < 1e-12
    checks["synthetic_pandas_missing"] = int(pd.Series([1.0, None]).isna().sum()) == 1
    checks["synthetic_hgbdt_import"] = HistGradientBoostingClassifier is not None

    cuda_report: dict = {"status": "NOT REQUESTED"}
    cuda_equivalence = "NOT_APPLICABLE"
    if kind == "gpu":
        import torch

        packages["torch"] = torch.__version__
        checks["torch_version"] = torch.__version__ == "2.11.0+cu128"
        checks["cuda_available"] = bool(torch.cuda.is_available())
        smi = shutil.which("nvidia-smi")
        driver_info = None
        if smi:
            proc = subprocess.run(
                [smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                driver_info = proc.stdout.strip()
        if torch.cuda.is_available():
            from digital_4739767_m4.models import ImplicitALSModel
            from digital_4739767_m4.neighbors_blocked import BlockedNeighborConfig, blocked_cosine_neighbors

            torch.backends.cuda.matmul.allow_tf32 = False
            x = torch.arange(12, device="cuda", dtype=torch.float64).reshape(3, 4)
            matmul_ok = bool(torch.equal((x @ x.T).cpu(), (x.cpu() @ x.cpu().T)))
            checks["cuda_matmul_exact_f64"] = matmul_ok

            rng = np.random.default_rng(42)
            feat = sp.csr_matrix((rng.random((256, 20)) < 0.35).astype(np.float64) * rng.random((256, 20)))
            qs = np.arange(64, dtype=np.int64)
            d_cpu, i_cpu = blocked_cosine_neighbors(feat, qs, BlockedNeighborConfig(n_neighbors=10, dtype="float64", device="numpy"))
            d_gpu, i_gpu = blocked_cosine_neighbors(feat, qs, BlockedNeighborConfig(n_neighbors=10, dtype="float64", device="cuda"))
            nb_max_diff = float(np.max(np.abs(d_cpu - d_gpu)))
            nb_ok = bool(np.array_equal(i_cpu, i_gpu) and nb_max_diff <= 1e-12)
            checks["cuda_neighbors_equivalence"] = nb_ok

            inter = sp.csr_matrix((rng.random((128, 24)) < 0.15).astype(np.float32))
            m_cpu = ImplicitALSModel(factors=8, iterations=3, random_state=42, solver_mode="reference_cpu").fit_matrix(inter)
            m_gpu = ImplicitALSModel(factors=8, iterations=3, random_state=42, solver_mode="batched_cuda").fit_matrix(inter)
            als_max_diff = float(np.max(np.abs(m_cpu.score_batch(qs) - m_gpu.score_batch(qs))))
            als_ok = bool(als_max_diff <= 1e-5)
            checks["cuda_als_equivalence"] = als_ok

            eq_pass = matmul_ok and nb_ok and als_ok
            cuda_equivalence = "PASS" if eq_pass else "FAIL"
            prop = torch.cuda.get_device_properties(0)
            cuda_report = {
                "status": cuda_equivalence,
                "cuda_equivalence": cuda_equivalence,
                "device": prop.name,
                "vram_gib": round(prop.total_memory / (1024 ** 3), 2),
                "compute_capability": f"{prop.major}.{prop.minor}",
                "torch_cuda": torch.version.cuda,
                "nvidia_smi": driver_info,
                "neighbors_max_abs_diff": nb_max_diff,
                "als_score_max_abs_diff": als_max_diff,
            }
        else:
            checks["cuda_matmul_exact_f64"] = False
            checks["cuda_neighbors_equivalence"] = False
            checks["cuda_als_equivalence"] = False
            cuda_equivalence = "FAIL"
            cuda_report = {
                "status": "FAIL",
                "cuda_equivalence": "FAIL",
                "reason": "torch.cuda.is_available() is False",
                "nvidia_smi": driver_info,
            }

    pip_proc = subprocess.run([sys.executable, "-B", "-m", "pip", "check"], capture_output=True, text=True)
    checks["pip_check"] = pip_proc.returncode == 0

    disk = shutil.disk_usage(expected_prefix.parent if expected_prefix.parent.exists() else Path.cwd())
    mem_limits = detect_system_memory_limits()
    hardware = {
        "cpu_count": os.cpu_count(),
        "memory_limits": mem_limits,
        "disk_total_gib": round(disk.total / (1024 ** 3), 2),
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
    }

    return {
        "receipt_type": "environment_gpu_check_only",
        "authorizes_scientific_training": False,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "cuda_equivalence": cuda_equivalence,
        "kind": kind,
        "pipeline_version": PACKAGE_VERSION,
        "pipeline_code_sha256": compute_pipeline_code_sha256(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "hardware": hardware,
        "packages": packages,
        "checks": checks,
        "cuda": cuda_report,
        "historically_exact_environment": False,
        "transitive_packages": sorted((dist.metadata["Name"], dist.version) for dist in metadata.distributions()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["repro", "gpu"], required=True)
    parser.add_argument("--expected-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = verify(args.kind, args.expected_prefix)
    if args.output:
        allowed_dir = HERE / "results"
        allowed_dir.mkdir(parents=True, exist_ok=True)
        if args.output.resolve().parent != allowed_dir.resolve():
            raise RuntimeError("Output must remain inside this mission results directory.")
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["status"] == "PASS" else 1)
