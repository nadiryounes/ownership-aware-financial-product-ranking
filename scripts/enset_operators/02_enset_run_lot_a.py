#!/usr/bin/env python3
"""ENSET Script 02 (Read-Only, Zero Retraining): Full resumable LOT A suite (A01-A09)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.pipeline_runner import (
    load_products_catalog,
    load_santander_panel_normalized,
    verify_private_manifest,
)
from digital_4739767_m7c.a01_integrity import run_a01_integrity_audit
from digital_4739767_m7c.a02_validation_audit import run_a02_validation_audit
from digital_4739767_m7c.a03_statistical_repro import run_a03_statistical_reproduction
from digital_4739767_m7c.a04_top7_metrics import run_a04_top7_evaluation
from digital_4739767_m7c.a05_candidate_ceilings import run_a05_candidate_and_ceiling_analysis
from digital_4739767_m7c.a06_history_stratification import run_a06_history_stratification
from digital_4739767_m7c.a07_popularity_drift import run_a07_popularity_drift
from digital_4739767_m7c.a08_mcnba_factorial import run_a08_mcnba_factorial
from digital_4739767_m7c.a09_hprr_blend_audit import run_a09_hprr_blend_audit
from digital_4739767_m7c.common import (
    Mission07CStageManager,
    PrimaryRunContext,
    StageInterruptedForResumeTest,
    assert_disjoint_path,
    json_safe,
)

ALL_LOT_A_STEPS: tuple[str, ...] = ("A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09")


def run_lot_a_suite(
    ctx: PrimaryRunContext,
    output_dir: Path,
    *,
    steps: tuple[str, ...] = ALL_LOT_A_STEPS,
    strict_enset: bool = False,
    protected_paths: list[Path | None] | None = None,
    interrupt_after_steps: int | None = None,
    emit_terminal_progress: bool = False,
) -> dict:
    out = Path(output_dir).resolve()
    step_set = tuple(s.upper() for s in steps)
    for s in step_set:
        if s not in ALL_LOT_A_STEPS:
            raise ValueError(f"Unknown LOT A step '{s}'. Allowed: {ALL_LOT_A_STEPS}")

    summary: dict = {"steps": {}}
    top7_df_cache = None

    with Mission07CStageManager(
        out,
        stage_name="lot_a_readonly_analyses",
        protected_paths=protected_paths or [ctx.primary_run_dir, ctx.cache_reader.cache_dir],
        run_fingerprint={
            "primary_aggregate_sha256": ctx.aggregate_sha256,
            "pipeline_code_sha256": ctx.pipeline_code_sha256,
            "strict_enset": bool(strict_enset),
        },
        interrupt_after_steps=interrupt_after_steps,
        emit_terminal_progress=emit_terminal_progress,
    ) as mgr:
        if "A01" in step_set:
            res_a01 = mgr.run_step(
                "A01_integrity",
                lambda: run_a01_integrity_audit(ctx, output_dir=out, strict_enset_expectations=strict_enset),
                expected_outputs=[out / "ARTIFACT_INTEGRITY_REPORT.json"],
            )
            summary["steps"]["A01"] = {"status": res_a01["status"]}
            if res_a01["status"] != "PASS":
                raise RuntimeError("LOT A halted: A01 integrity/alignment verification FAILED.")

        if "A02" in step_set:
            res_a02 = mgr.run_step(
                "A02_validation_audit",
                lambda: run_a02_validation_audit(ctx, output_dir=out)["audit_report"],
                expected_outputs=[
                    out / "VALIDATION_ALL_154_CONFIGS.csv",
                    out / "VALIDATION_WINNERS.csv",
                    out / "HYPERPARAMETER_SELECTION_AUDIT.json",
                ],
            )
            summary["steps"]["A02"] = {"status": res_a02["status"], "configs": res_a02["total_configurations_audited"]}

        if "A03" in step_set:
            res_a03 = mgr.run_step(
                "A03_statistical_repro",
                lambda: run_a03_statistical_reproduction(ctx, output_dir=out)["report"],
                expected_outputs=[
                    out / "STATISTICAL_REPRODUCTION_REPORT.json",
                    out / "PAIRED_COMPARISONS.csv",
                    out / "ABLATION_STATISTICS.csv",
                ],
            )
            summary["steps"]["A03"] = {"status": res_a03["status"]}

        if "A04" in step_set:
            def _do_a04():
                nonlocal top7_df_cache
                out4 = run_a04_top7_evaluation(ctx, output_dir=out)
                top7_df_cache = out4["top7_df"]
                return out4["feasibility"]

            res_a04 = mgr.run_step(
                "A04_top7_metrics",
                _do_a04,
                expected_outputs=[out / "TOP7_METRICS.csv", out / "TOP7_RECOVERY_FEASIBILITY.json"],
            )
            summary["steps"]["A04"] = {
                "status": res_a04["status"],
                "b03_refits_needed": res_a04["total_b03_refits_needed_for_all_8_families"],
            }

        if "A05" in step_set:
            import pandas as pd

            def _do_a05():
                t7 = top7_df_cache
                if t7 is None and (out / "TOP7_METRICS.csv").is_file():
                    t7 = pd.read_csv(out / "TOP7_METRICS.csv")
                out5 = run_a05_candidate_and_ceiling_analysis(ctx, output_dir=out, top7_df=t7)
                return {
                    "status": "PASS",
                    "candidate_rows": int(len(out5["candidate_distributions_df"])),
                    "ceiling_rows": int(len(out5["theoretical_ceilings_df"])),
                }

            res_a05 = mgr.run_step(
                "A05_candidate_ceilings",
                _do_a05,
                expected_outputs=[out / "CANDIDATE_DISTRIBUTIONS.csv", out / "THEORETICAL_METRIC_CEILINGS.csv"],
            )
            summary["steps"]["A05"] = res_a05

        if "A06" in step_set:
            res_a06 = mgr.run_step(
                "A06_history_stratification",
                lambda: {"status": "PASS", "rows": int(len(run_a06_history_stratification(ctx, output_dir=out)))},
                expected_outputs=[out / "HISTORY_STRATIFIED_RESULTS.csv"],
            )
            summary["steps"]["A06"] = res_a06

        if "A07" in step_set:
            res_a07 = mgr.run_step(
                "A07_popularity_drift",
                lambda: run_a07_popularity_drift(ctx, output_dir=out)["drift_analysis"],
                expected_outputs=[out / "MONTHLY_ADOPTION_DISTRIBUTIONS.csv", out / "POPULARITY_DRIFT_ANALYSIS.json"],
            )
            summary["steps"]["A07"] = {"status": res_a07["status"], "months": len(res_a07["transition_months_analyzed"])}

        if "A08" in step_set:
            res_a08 = mgr.run_step(
                "A08_mcnba_factorial",
                lambda: run_a08_mcnba_factorial(ctx, output_dir=out)["short_list_diagnostics"],
                expected_outputs=[
                    out / "MCNBA_FACTORIAL_RESULTS.csv",
                    out / "PARETO_FRONT_2D.csv",
                    out / "PARETO_FRONT_3D.csv",
                    out / "POLICY_PAIRED_COMPARISONS.csv",
                    out / "SHORT_LIST_DIAGNOSTICS.json",
                ],
            )
            summary["steps"]["A08"] = {
                "status": res_a08["status"],
                "mcnba_evals": res_a08["mcnba_evaluations_completed"],
                "mmr_evals": res_a08["mmr_evaluations_completed"],
            }

        if "A09" in step_set:
            res_a09 = mgr.run_step(
                "A09_hprr_blend_audit",
                lambda: run_a09_hprr_blend_audit(ctx, output_dir=out)["audit_summary"],
                expected_outputs=[
                    out / "HPRR_BLEND_SENSITIVITY.csv",
                    out / "HPRR_ARCHITECTURE_AUDIT.md",
                    out / "HPRR_BLEND_AUDIT_SUMMARY.json",
                ],
            )
            summary["steps"]["A09"] = {
                "status": res_a09["status"],
                "component_recovery_status": res_a09["component_recovery_status"],
            }

    summary["status"] = "PASS"
    summary["retraining_performed"] = False
    atomic_write_json(out / "LOT_A_RUN_SUMMARY.json", json_safe(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission 07-C Script 02: Full LOT A read-only suite (A01-A09)")
    parser.add_argument("--primary-run-dir", type=Path, required=True)
    parser.add_argument("--primary-cache-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--search-plan", type=Path, default=ROOT / "HYPERPARAMETER_SEARCH_PLAN.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=str, default=",".join(ALL_LOT_A_STEPS))
    parser.add_argument("--strict-enset", action="store_true")
    parser.add_argument("--interrupt-after-steps", type=int, default=None)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    assert_disjoint_path(args.output_dir, [args.primary_run_dir, args.primary_cache_dir, args.data_root], label="output_dir")
    mres = verify_private_manifest(args.data_root, args.manifest)
    products_df, product_ids = load_products_catalog(
        Path(mres["resolved_paths"]["banking_nba_data/santander_prepared_v2/products.csv"])
    )
    panel_df = load_santander_panel_normalized(
        Path(mres["resolved_paths"]["banking_nba_data/santander_raw/train_ver2.csv"]),
        product_ids=product_ids,
    )
    search_plan = json.loads(args.search_plan.read_text(encoding="utf-8"))
    ctx = PrimaryRunContext(
        primary_run_dir=args.primary_run_dir,
        panel_df=panel_df,
        products_df=products_df,
        product_ids=product_ids,
        primary_cache_dir=args.primary_cache_dir,
        search_plan=search_plan,
    )
    steps = tuple(s.strip().upper() for s in args.steps.split(",") if s.strip())
    try:
        out_sum = run_lot_a_suite(
            ctx,
            args.output_dir,
            steps=steps,
            strict_enset=bool(args.strict_enset),
            protected_paths=[args.primary_run_dir, args.primary_cache_dir, args.data_root],
            interrupt_after_steps=args.interrupt_after_steps,
            emit_terminal_progress=bool(args.progress),
        )
    except StageInterruptedForResumeTest as exc:
        print(json.dumps({"status": "INTERRUPTED", "reason": str(exc)}, indent=2))
        return 2
    print(json.dumps(out_sum, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
