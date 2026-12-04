"""Portable Mission 14 release integrity, CLI help, manifest adapter, aggregate reproduction, and synthetic smoke tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def test_01_verify_release_integrity_cli_and_hashes() -> None:
    r = subprocess.run(
        [PY, str(REPO_ROOT / "scripts" / "verify_release_integrity.py")],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(r.stdout)
    assert data["status"] == "PASS"
    assert data["frozen_m06_matches"] is True
    assert data["corrected_b01_matches"] is True
    assert data["forbidden_historical_b01_hits"] == []
    assert data["manifest_failures"] == []


def test_02_cli_help_all_portable_scripts() -> None:
    for rel in (
        "scripts/reproduce_aggregates.py",
        "scripts/run_experiment.py",
        "scripts/prepare_local_manifest.py",
        "scripts/verify_release_integrity.py",
    ):
        r = subprocess.run([PY, str(REPO_ROOT / rel), "--help"], capture_output=True, text=True, cwd=str(REPO_ROOT))
        assert r.returncode == 0, f"--help failed for {rel}: {r.stderr}"


def test_03_aggregate_reproduction_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "reproduced_aggregates"
    r = subprocess.run(
        [PY, str(REPO_ROOT / "scripts" / "reproduce_aggregates.py"), "--output", str(out_dir)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert r.returncode == 0, r.stdout + r.stderr
    checks = json.loads((out_dir / "CHECKS.json").read_text(encoding="utf-8"))
    assert checks["status"] == "PASS"
    assert checks["top5_rows"] == 81
    assert checks["top7_rows"] == 162
    assert checks["policy_rows"] == 900
    assert checks["fit_calls"] == 0
    assert checks["figures_regenerated"] == 3


def test_04_prepare_local_manifest_synthetic_demo_and_verify(tmp_path: Path) -> None:
    demo_root = tmp_path / "synthetic_data_root"
    r = subprocess.run(
        [
            PY,
            str(REPO_ROOT / "scripts" / "prepare_local_manifest.py"),
            "--mode",
            "synthetic-demo",
            "--data-root",
            str(demo_root),
            "--n-users",
            "36",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads(r.stdout)
    assert res["verification"] == "PASS"
    assert Path(res["manifest_path"]).is_file()


def test_05_run_experiment_synthetic_smoke(tmp_path: Path) -> None:
    run_dir = tmp_path / "synthetic_smoke_run"
    r = subprocess.run(
        [
            PY,
            str(REPO_ROOT / "scripts" / "run_experiment.py"),
            "--mode",
            "smoke-synthetic",
            "--run-dir",
            str(run_dir),
            "--gru-backend",
            "numpy_reference",
            "--als-solver",
            "batched_cpu",
            "--disable-persistent-cache",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert r.returncode == 0, r.stdout + r.stderr
    agg_files = list(run_dir.rglob("*aggregate*.json")) + list(run_dir.rglob("*summary*.json"))
    assert len(agg_files) > 0
