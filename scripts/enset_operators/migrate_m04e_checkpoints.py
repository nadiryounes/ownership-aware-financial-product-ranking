#!/usr/bin/env python3
"""EXPERIMENTAL (NOT AUTHORIZED FOR PRIMARY SCIENTIFIC RUN — OPT-A04):
Verified read-only migration utility for Mission 04E checkpoints.

Decision retained after independent audit (OPT-A04):
- Primary Santander runs MUST start fresh in `primary_run_opt_b` with ZERO migrated checkpoints.
- Preserve `primary_run` read-only as comparative reference only.
- Refuses `mode == "scientific_training"` unless explicitly overridden with
  `allow_experimental_primary_migration=True` / `--allow-experimental-migration`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4 import __version__ as PACKAGE_VERSION
from digital_4739767_m4.orchestrator import (
    ExperimentOrchestrator,
    RunConfig,
    atomic_write_json,
    collect_software_versions,
    compute_pipeline_code_sha256,
    sha256_bytes,
    sha256_file,
)
from digital_4739767_m4.pipeline_runner import (
    RuntimeHardwarePolicy,
    build_immutable_run_config,
    compute_search_plan_sha256,
    verify_private_manifest,
)

EXPERIMENTAL_NOT_AUTHORIZED_FOR_PRIMARY_RUN: bool = True

# Strictly bounded set of families/steps with demonstrated 04E <-> 06-OPT equivalence
ELIGIBLE_MIGRATION_FAMILIES: frozenset[str] = frozenset(
    {
        "global_popularity",
        "segment_popularity",
        "item_cf",
        "cluster_item_cf",
        "implicit_als",
    }
)
ELIGIBLE_MIGRATION_STEPS: frozenset[str] = frozenset(
    {
        "cohort_and_censoring_diagnostics",
        "validation_tune",
        "validation_select_winner",
    }
)


def _check_run_compatibility(src_cfg: dict[str, Any], target_cfg: RunConfig) -> list[str]:
    """Compare source Mission 04E RunConfig against target Mission 06-OPT RunConfig."""
    errors: list[str] = []
    tgt_d = json.loads(target_cfg.canonical_json())

    if src_cfg.get("search_plan_sha256") != tgt_d.get("search_plan_sha256"):
        errors.append("search_plan_sha256 mismatch between source and target runs.")
    if src_cfg.get("expected_input_hashes") != tgt_d.get("expected_input_hashes"):
        errors.append("expected_input_hashes mismatch between source and target runs.")
    if src_cfg.get("mode") != tgt_d.get("mode"):
        errors.append(f"mode mismatch: source={src_cfg.get('mode')} vs target={tgt_d.get('mode')}.")
    if int(src_cfg.get("seed", -1)) != int(tgt_d.get("seed", -2)):
        errors.append("run seed mismatch between source and target runs.")

    src_fp = src_cfg.get("runtime_fingerprint", {})
    tgt_fp = tgt_d.get("runtime_fingerprint", {})
    for field_name in ("transition_policy", "seeds", "temporal", "families"):
        if src_fp.get(field_name) != tgt_fp.get(field_name):
            errors.append(f"runtime_fingerprint.{field_name} mismatch between source and target.")

    src_rh = src_fp.get("runtime_hardware", {})
    tgt_rh = tgt_fp.get("runtime_hardware", {})
    for sci_key in (
        "als_solver_mode",
        "neighbor_backend",
        "neighbor_dtype",
        "gbdt_backend",
        "gru_backend",
        "gru_device",
        "gru_min_history_months",
        "p3_max_users",
        "negatives_per_positive",
        "max_positive_pairs",
    ):
        if src_rh.get(sci_key) != tgt_rh.get(sci_key):
            errors.append(
                f"runtime_hardware.{sci_key} mismatch: source={src_rh.get(sci_key)} vs target={tgt_rh.get(sci_key)}."
            )
    return errors


def migrate_verified_checkpoints(
    *,
    source_run_dir: Path,
    target_run_dir: Path,
    target_run_config: RunConfig,
    dry_run: bool = False,
    allow_experimental_primary_migration: bool = False,
) -> dict[str, Any]:
    """EXPERIMENTAL utility (NOT authorized for primary scientific_training runs — OPT-A04)."""
    if target_run_config.mode == "scientific_training" and not allow_experimental_primary_migration:
        raise RuntimeError(
            "Checkpoint migration is NOT authorized for primary scientific_training runs (OPT-A04). "
            "Start a clean homogeneous run in primary_run_opt_b instead, keeping primary_run read-only as reference."
        )
    src_dir = Path(source_run_dir).resolve()
    tgt_dir = Path(target_run_dir).resolve()
    if src_dir == tgt_dir:
        raise ValueError("Refusing in-place migration: target_run_dir must be distinct from source_run_dir.")

    src_cfg_path = src_dir / "run_config.immutable.json"
    src_state_path = src_dir / "checkpoint_state.json"
    src_ckpt_dir = src_dir / "checkpoints"
    if not src_cfg_path.is_file() or not src_state_path.is_file() or not src_ckpt_dir.is_dir():
        raise FileNotFoundError(f"Source run directory missing required checkpoint files: {src_dir}")

    src_cfg_text = src_cfg_path.read_text(encoding="utf-8")
    src_cfg_sha = sha256_bytes(src_cfg_text.encode("utf-8"))
    src_cfg = json.loads(src_cfg_text)
    src_state = json.loads(src_state_path.read_text(encoding="utf-8"))
    if src_state.get("config_sha256") != src_cfg_sha:
        raise RuntimeError("Source run checkpoint_state.json config_sha256 does not match run_config.immutable.json.")

    compat_errors = _check_run_compatibility(src_cfg, target_run_config)
    if compat_errors:
        raise RuntimeError(f"Checkpoint migration blocked by compatibility errors: {compat_errors}")

    src_code_sha = str(src_cfg.get("pipeline_code_sha256", ""))
    src_ver = str(src_cfg.get("pipeline_version", "unknown"))
    src_run_id = str(src_cfg.get("run_id", "unknown"))

    tgt_cfg_sha = target_run_config.config_sha256()
    tgt_code_sha = target_run_config.pipeline_code_sha256

    migrated_meta: dict[str, dict[str, Any]] = {}
    migrated_records: dict[str, dict[str, Any]] = {}
    skipped_or_recompute: list[dict[str, Any]] = []

    for key, step_entry in sorted(src_state.get("completed_steps", {}).items()):
        ckpt_file = src_ckpt_dir / f"{key}.json"
        if not ckpt_file.is_file():
            skipped_or_recompute.append({"key": key, "reason": "missing_source_checkpoint_file"})
            continue
        raw_bytes = ckpt_file.read_bytes()
        ckpt_sha = sha256_bytes(raw_bytes)
        try:
            saved = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            skipped_or_recompute.append({"key": key, "reason": f"corrupt_json:{exc}"})
            continue

        if saved.get("status") != "PASS":
            skipped_or_recompute.append({"key": key, "reason": f"non_pass_status:{saved.get('status')}"})
            continue
        if saved.get("config_sha256") != src_cfg_sha or saved.get("pipeline_code_sha256") != src_code_sha:
            skipped_or_recompute.append({"key": key, "reason": "source_digest_mismatch"})
            continue

        step_name = str(saved.get("step", ""))
        hierarchy = saved.get("hierarchy", {})
        fam = hierarchy.get("family")

        if step_name not in ELIGIBLE_MIGRATION_STEPS:
            skipped_or_recompute.append({"key": key, "reason": f"step_not_migratable:{step_name}"})
            continue
        if step_name != "cohort_and_censoring_diagnostics" and fam not in ELIGIBLE_MIGRATION_FAMILIES:
            skipped_or_recompute.append({"key": key, "reason": f"family_requires_recalculation:{fam}"})
            continue

        migrated_meta[key] = {
            "step": step_name,
            "family": fam,
            "origin": hierarchy.get("origin"),
            "config_id": hierarchy.get("config_id"),
            "seed": hierarchy.get("seed"),
            "source_checkpoint_sha256": ckpt_sha,
            "source_completed_at_utc": saved.get("completed_at_utc"),
            "source_elapsed_seconds": saved.get("elapsed_seconds"),
            "equivalence_basis": "verified_04e_to_06opt_exact_or_float64_equivalent_family",
        }
        migrated_records[key] = saved

    migrated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    audit_report: dict[str, Any] = {
        "status": "PASS",
        "migration_schema_version": "0.6.0-opt-migration-v1",
        "migrated_at_utc": migrated_at,
        "dry_run": bool(dry_run),
        "source_run_dir": str(src_dir),
        "source_run_id": src_run_id,
        "source_pipeline_version": src_ver,
        "source_config_sha256": src_cfg_sha,
        "source_pipeline_code_sha256": src_code_sha,
        "target_run_dir": str(tgt_dir),
        "target_run_id": target_run_config.run_id,
        "target_pipeline_version": target_run_config.pipeline_version,
        "target_config_sha256": tgt_cfg_sha,
        "target_pipeline_code_sha256": tgt_code_sha,
        "eligible_families": sorted(ELIGIBLE_MIGRATION_FAMILIES),
        "migrated_count": len(migrated_meta),
        "skipped_or_recompute_count": len(skipped_or_recompute),
        "migrated_checkpoints": migrated_meta,
        "skipped_or_recompute": skipped_or_recompute,
        "source_run_modified": False,
    }

    if dry_run:
        return audit_report

    with ExperimentOrchestrator(tgt_dir, target_run_config) as orch:
        state = orch.initialize_or_resume()
        atomic_write_json(orch.migration_audit_path, audit_report)
        audit_sha = sha256_file(orch.migration_audit_path)

        for key, saved in migrated_records.items():
            new_rec = dict(saved)
            new_rec["provenance_type"] = "MIGRATED_FROM_M04E_VERIFIED"
            new_rec["config_sha256"] = tgt_cfg_sha
            new_rec["pipeline_code_sha256"] = tgt_code_sha
            new_rec["migration_provenance"] = {
                "source_run_dir": str(src_dir),
                "source_run_id": src_run_id,
                "source_pipeline_version": src_ver,
                "source_config_sha256": src_cfg_sha,
                "source_pipeline_code_sha256": src_code_sha,
                "source_checkpoint_sha256": migrated_meta[key]["source_checkpoint_sha256"],
                "migration_audit_sha256": audit_sha,
                "migrated_at_utc": migrated_at,
            }
            ckpt_out = orch.checkpoints_dir / f"{key}.json"
            atomic_write_json(ckpt_out, new_rec)
            state["completed_steps"][key] = {
                "status": "PASS",
                "provenance_type": "MIGRATED_FROM_M04E_VERIFIED",
                "checkpoint_file": str(ckpt_out.relative_to(tgt_dir)),
                "completed_at_utc": saved.get("completed_at_utc"),
                "migrated_at_utc": migrated_at,
                "elapsed_seconds": saved.get("elapsed_seconds"),
            }
        state["migration_audit_sha256"] = audit_sha
        state["migrated_checkpoints_count"] = len(migrated_records)
        state["status"] = "MIGRATED_READY_FOR_RESUME"
        atomic_write_json(orch.state_path, state)

    audit_report["migration_audit_sha256"] = audit_sha
    audit_report["experimental_not_authorized_for_primary_run"] = EXPERIMENTAL_NOT_AUTHORIZED_FOR_PRIMARY_RUN
    audit_report["opt_a04_policy"] = "ABANDONED_FOR_PRIMARY_RUN_USE_FRESH_HOMOGENEOUS_RUN"
    return audit_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="EXPERIMENTAL (NOT authorized for primary scientific run — OPT-A04): Migrate verified Mission 04E checkpoints"
    )
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--target-run-dir", type=Path, required=True)
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--mission05-receipt", type=Path, default=None)
    parser.add_argument("--unlock-scientific-training", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-experimental-migration",
        action="store_true",
        help="Explicitly override OPT-A04 block for experimental non-primary runs only.",
    )
    args = parser.parse_args()

    src_cfg = json.loads((args.source_run_dir / "run_config.immutable.json").read_text(encoding="utf-8"))
    search_plan = json.loads(args.search_plan.read_text(encoding="utf-8"))
    src_rh = src_cfg.get("runtime_fingerprint", {}).get("runtime_hardware", {})

    runtime = RuntimeHardwarePolicy(
        als_solver_mode=src_rh.get("als_solver_mode", "batched_cpu"),
        neighbor_backend=src_rh.get("neighbor_backend", "blocked_revised_cpu"),
        neighbor_dtype=src_rh.get("neighbor_dtype", "float64"),
        gbdt_backend=src_rh.get("gbdt_backend", "hist_gbdt"),
        gru_backend=src_rh.get("gru_backend", "auto"),
        gru_device=src_rh.get("gru_device", "cpu"),
        gru_min_history_months=int(src_rh.get("gru_min_history_months", 2)),
        gru_sensitivity_min_history_months=tuple(src_rh.get("gru_sensitivity_min_history_months", ())),
        ablation_seed_mode=src_rh.get("ablation_seed_mode", "primary_3_seeds"),
        policy_seed_mode=src_rh.get("policy_seed_mode", "primary_3_seeds"),
        max_cached_bundles=int(src_rh.get("max_cached_bundles", 4)),
        max_aux_cache_entries=int(src_rh.get("max_aux_cache_entries", 16)),
        max_positive_pairs=src_rh.get("max_positive_pairs", 50000),
        negatives_per_positive=int(src_rh.get("negatives_per_positive", 4)),
        bootstrap_replications=int(src_rh.get("bootstrap_replications", 1000)),
        permutation_replications=int(src_rh.get("permutation_replications", 10000)),
        p3_max_users=src_rh.get("p3_max_users", 10000),
        enforce_scalar_oracle_check=bool(src_rh.get("enforce_scalar_oracle_check", True)),
    )

    input_hashes = dict(src_cfg.get("expected_input_hashes", {}))
    if args.data_root is not None and args.manifest is not None:
        manifest_info = verify_private_manifest(args.data_root, args.manifest)
        input_hashes = manifest_info["file_hashes"]

    src_fp = src_cfg.get("runtime_fingerprint", {})
    target_rc = build_immutable_run_config(
        run_id=args.run_id or f"{src_cfg.get('run_id', 'run')}_opt_exp",
        stage=str(src_cfg.get("stage", "scientific_training")),
        mode=str(src_cfg.get("mode", "scientific_training")),
        seed=int(src_cfg.get("seed", 42)),
        search_plan=search_plan,
        runtime=runtime,
        families=tuple(src_fp.get("families", ())),
        run_ablations=bool(src_fp.get("run_ablations", True)),
        run_policies=bool(src_fp.get("run_policies", True)),
        run_statistics=bool(src_fp.get("run_statistics", True)),
        run_negative_sampling_comparisons=bool(src_fp.get("run_negative_sampling_comparisons", False)),
        max_memory_mib=src_cfg.get("max_memory_mib"),
        min_free_disk_gib=float(src_cfg.get("min_free_disk_gib", 1.0)),
        expected_input_hashes=input_hashes,
        allow_scientific_training=bool(args.unlock_scientific_training),
        enset_mission_05_receipt_path=str(args.mission05_receipt) if args.mission05_receipt else src_cfg.get("enset_mission_05_receipt_path"),
        extra_parameters=dict(src_cfg.get("parameters", {})),
    )

    report = migrate_verified_checkpoints(
        source_run_dir=args.source_run_dir,
        target_run_dir=args.target_run_dir,
        target_run_config=target_rc,
        dry_run=bool(args.dry_run),
        allow_experimental_primary_migration=bool(args.allow_experimental_migration),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
