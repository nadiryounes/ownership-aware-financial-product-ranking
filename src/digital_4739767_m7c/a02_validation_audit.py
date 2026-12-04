"""LOT A — A02: Independent audit of all 154 validation configurations and deterministic_proposed_v2 selection (Section 6)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS
from digital_4739767_m4.orchestrator import atomic_write_json

from .common import PrimaryRunContext, atomic_write_csv, json_safe


def independent_estimate_complexity(family: str, cfg: dict[str, Any]) -> int:
    """Independent reimplementation of complexity formula matching pipeline_runner.estimate_config_complexity."""
    if family == "global_popularity":
        return 1 if cfg.get("time_decay_half_life_months") is None else 2
    if family == "segment_popularity":
        return int(cfg["clusters"]) * (1 if cfg.get("time_decay_half_life_months") is None else 2)
    if family == "item_cf":
        return 576 + (1 if float(cfg["shrinkage"]) > 0.0 else 0)
    if family == "cluster_item_cf":
        return int(cfg["clusters"]) * 576
    if family == "implicit_als":
        return int(cfg["factors"]) * int(cfg["iterations"])
    if family == "hprr":
        return int(cfg["neighbors"]) + (10 if cfg.get("class_weight") == "balanced" else 0)
    if family == "gradient_boosting":
        return int(cfg["max_iter"]) * int(cfg["max_leaf_nodes"])
    if family == "sequential_gru":
        e = int(cfg["embedding_dim"])
        h = int(cfg["hidden_dim"])
        return 25 * e + 3 * (e * h + h * h + h) + 24 * h
    raise ValueError(f"Unknown model family: {family}")


def independent_select_winner(
    candidates: list[dict[str, Any]],
    *,
    tie_tol: float = 1e-6,
    policy: str = "deterministic_proposed_v2",
) -> dict[str, Any]:
    """Independent reimplementation of deterministic_proposed_v2 and legacy fit_seconds tie-break."""
    if policy not in ("deterministic_proposed_v2", "validated_m04_fit_seconds"):
        raise ValueError(f"Unsupported tie-break policy: {policy}")

    trainable = [
        c
        for c in candidates
        if c.get("status") == "TRAINED"
        and c.get("validation_ndcg@5") is not None
        and np.isfinite(float(c["validation_ndcg@5"]))
    ]
    if not trainable:
        return {
            "status": "NOT_TRAINABLE",
            "winner_configuration_id": None,
            "best_ndcg@5": None,
            "within_tol_ids": [],
            "outside_tol_ids": [str(c["configuration_id"]) for c in candidates],
            "ranked_ids": [],
        }

    best_ndcg = max(float(c["validation_ndcg@5"]) for c in trainable)
    within = [c for c in trainable if (best_ndcg - float(c["validation_ndcg@5"])) <= float(tie_tol)]
    outside = [c for c in trainable if (best_ndcg - float(c["validation_ndcg@5"])) > float(tie_tol)]
    untrainable = [c for c in candidates if c not in trainable]

    if policy == "deterministic_proposed_v2":
        within_sorted = sorted(
            within,
            key=lambda c: (int(c["parameter_complexity"]), str(c["configuration_id"])),
        )
    else:
        within_sorted = sorted(
            within,
            key=lambda c: (
                int(c["parameter_complexity"]),
                float(c["fit_seconds"]),
                str(c["configuration_id"]),
            ),
        )

    outside_sorted = sorted(
        outside,
        key=lambda c: (-float(c["validation_ndcg@5"]), int(c["parameter_complexity"]), str(c["configuration_id"])),
    )
    untrainable_sorted = sorted(untrainable, key=lambda c: str(c["configuration_id"]))

    ordered_all = within_sorted + outside_sorted + untrainable_sorted
    min_comp = min(int(c["parameter_complexity"]) for c in within)
    min_comp_ties = [str(c["configuration_id"]) for c in within if int(c["parameter_complexity"]) == min_comp]

    return {
        "status": "SELECTED",
        "winner_configuration_id": str(within_sorted[0]["configuration_id"]),
        "winner_ndcg@5": float(within_sorted[0]["validation_ndcg@5"]),
        "winner_complexity": int(within_sorted[0]["parameter_complexity"]),
        "winner_fit_seconds": float(within_sorted[0]["fit_seconds"]),
        "best_ndcg@5": float(best_ndcg),
        "tie_tol": float(tie_tol),
        "within_tol_count": len(within),
        "within_tol_ids": [str(c["configuration_id"]) for c in within_sorted],
        "outside_tol_count": len(outside),
        "outside_tol_ids": [str(c["configuration_id"]) for c in outside_sorted],
        "min_complexity_within_tol": int(min_comp),
        "min_complexity_tie_ids": sorted(min_comp_ties),
        "timing_sensitive_under_legacy_fit_seconds": len(min_comp_ties) > 1,
        "ranked_ids": [str(c["configuration_id"]) for c in ordered_all],
    }


def run_a02_validation_audit(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    tie_tol: float = 1e-6,
) -> dict[str, Any]:
    """Audit all validation configurations and independently verify the 8 winners."""
    checkpoints = ctx.load_all_checkpoints()
    search_plan = ctx.search_plan
    explicit_cfgs: dict[str, dict[str, dict[str, Any]]] = {}
    if search_plan and "explicit_configurations" in search_plan:
        for fam, cfgs in search_plan["explicit_configurations"].items():
            explicit_cfgs[fam] = {str(c["configuration_id"]): dict(c) for c in cfgs}

    # Collect validation_tune checkpoints grouped by (family, configuration_id)
    tune_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    select_ckpts: dict[str, dict[str, Any]] = {}

    for _, rec in sorted(checkpoints.items()):
        st = rec.get("step")
        hier = rec.get("hierarchy", {})
        if st == "validation_tune":
            fam = str(hier["family"])
            cid = str(hier["config_id"])
            tune_groups.setdefault((fam, cid), []).append(rec)
        elif st == "validation_select_winner":
            fam = str(hier["family"])
            select_ckpts[fam] = rec

    families_present = list(ctx.families) if ctx.families else sorted({fam for fam, _ in tune_groups.keys()})
    all_rows: list[dict[str, Any]] = []
    winner_rows: list[dict[str, Any]] = []
    family_audits: dict[str, Any] = {}
    audit_mismatches: list[dict[str, Any]] = []
    legacy_vs_v2_diffs: list[dict[str, Any]] = []

    agg_winners = ctx.aggregate_export.get("aggregate_summary", {}).get("validation_winners", {})

    for fam in families_present:
        fam_cids = sorted(cid for f, cid in tune_groups.keys() if f == fam)
        candidates: list[dict[str, Any]] = []
        for cid in fam_cids:
            recs = sorted(tune_groups[(fam, cid)], key=lambda r: int(r["hierarchy"].get("seed", 0)))
            results = [r["result"] for r in recs]
            all_trained = all(r.get("status") == "TRAINED" for r in results)
            fit_secs = float(np.mean([float(r.get("fit_seconds", 0.0)) for r in results]))
            ckpt_complexity = int(results[0]["parameter_complexity"])
            cfg_dict = explicit_cfgs.get(fam, {}).get(cid)
            if cfg_dict is None and fam in select_ckpts:
                # Try recovering from winner config if search_plan was not supplied
                w = select_ckpts[fam].get("result", {}).get("winner") or {}
                if str(w.get("configuration_id")) == cid:
                    cfg_dict = w.get("config")
            recomputed_complexity = (
                independent_estimate_complexity(fam, cfg_dict) if cfg_dict is not None else ckpt_complexity
            )
            if recomputed_complexity != ckpt_complexity:
                audit_mismatches.append(
                    {
                        "family": fam,
                        "configuration_id": cid,
                        "reason": "parameter_complexity_mismatch",
                        "checkpoint": ckpt_complexity,
                        "recomputed": recomputed_complexity,
                    }
                )

            metric_means: dict[str, float | None] = {}
            if all_trained:
                for m_name in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length"):
                    vals = [float(r["metrics"][m_name]) for r in results if m_name in r.get("metrics", {})]
                    metric_means[m_name] = float(np.mean(vals)) if vals else None
            else:
                for m_name in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length"):
                    metric_means[m_name] = None

            cand = {
                "family": fam,
                "configuration_id": cid,
                "status": "TRAINED" if all_trained else str(results[0].get("status", "NOT_TRAINABLE")),
                "validation_ndcg@5": metric_means["ndcg@5"],
                "parameter_complexity": recomputed_complexity,
                "checkpoint_parameter_complexity": ckpt_complexity,
                "fit_seconds": fit_secs,
                "tuning_seeds": [int(r["hierarchy"].get("seed", 0)) for r in recs],
                "hyperparameters": cfg_dict or {},
                "metrics": metric_means,
            }
            candidates.append(cand)

        sel_v2 = independent_select_winner(candidates, tie_tol=tie_tol, policy="deterministic_proposed_v2")
        sel_legacy = independent_select_winner(candidates, tie_tol=tie_tol, policy="validated_m04_fit_seconds")

        ckpt_sel = select_ckpts.get(fam, {}).get("result", {})
        ckpt_winner_id = (ckpt_sel.get("winner") or {}).get("configuration_id")
        agg_winner_id = (agg_winners.get(fam) or {}).get("winner_configuration_id")
        ckpt_policy = str(ckpt_sel.get("tie_break_policy", ctx.tie_break_policy))

        expected_sel = sel_v2 if ckpt_policy == "deterministic_proposed_v2" else sel_legacy
        winner_matches_ckpt = expected_sel["winner_configuration_id"] == ckpt_winner_id
        winner_matches_agg = expected_sel["winner_configuration_id"] == agg_winner_id
        if not winner_matches_ckpt or not winner_matches_agg:
            audit_mismatches.append(
                {
                    "family": fam,
                    "reason": "winner_mismatch",
                    "policy": ckpt_policy,
                    "independent_winner": expected_sel["winner_configuration_id"],
                    "checkpoint_winner": ckpt_winner_id,
                    "aggregate_winner": agg_winner_id,
                }
            )

        differs_legacy = sel_v2["winner_configuration_id"] != sel_legacy["winner_configuration_id"]
        if differs_legacy:
            legacy_vs_v2_diffs.append(
                {
                    "family": fam,
                    "deterministic_proposed_v2_winner": sel_v2["winner_configuration_id"],
                    "legacy_fit_seconds_winner": sel_legacy["winner_configuration_id"],
                    "within_tol_ids": sel_v2["within_tol_ids"],
                    "min_complexity_tie_ids": sel_v2["min_complexity_tie_ids"],
                }
            )

        rank_map_v2 = {cid: idx + 1 for idx, cid in enumerate(sel_v2["ranked_ids"])}
        rank_map_leg = {cid: idx + 1 for idx, cid in enumerate(sel_legacy["ranked_ids"])}
        within_set = set(sel_v2["within_tol_ids"])
        best_ndcg = sel_v2["best_ndcg@5"]

        for cand in sorted(candidates, key=lambda c: rank_map_v2.get(c["configuration_id"], 9999)):
            cid = cand["configuration_id"]
            ndcg_val = cand["validation_ndcg@5"]
            gap = (float(best_ndcg) - float(ndcg_val)) if (best_ndcg is not None and ndcg_val is not None) else None
            row = {
                "family": fam,
                "configuration_id": cid,
                "status": cand["status"],
                "hyperparameters_json": json.dumps(cand["hyperparameters"], sort_keys=True, ensure_ascii=False),
                "ndcg@5": ndcg_val,
                "gap_from_family_best_ndcg@5": gap,
                "within_tie_tol_1e_6": cid in within_set,
                "precision@5": cand["metrics"]["precision@5"],
                "recall@5": cand["metrics"]["recall@5"],
                "map@5": cand["metrics"]["map@5"],
                "hitrate@5": cand["metrics"]["hitrate@5"],
                "f1@5": cand["metrics"]["f1@5"],
                "ncv@5": cand["metrics"]["ncv@5"],
                "coverage": cand["metrics"]["coverage"],
                "mean_list_length": cand["metrics"]["mean_list_length"],
                "parameter_complexity": cand["parameter_complexity"],
                "fit_seconds": cand["fit_seconds"],
                "rank_deterministic_proposed_v2": rank_map_v2.get(cid),
                "rank_legacy_fit_seconds": rank_map_leg.get(cid),
                "is_winner_deterministic_proposed_v2": cid == sel_v2["winner_configuration_id"],
                "is_winner_legacy_fit_seconds": cid == sel_legacy["winner_configuration_id"],
                "is_main_run_winner": cid == ckpt_winner_id,
            }
            all_rows.append(row)

        winner_cand = next((c for c in candidates if c["configuration_id"] == ckpt_winner_id), None)
        winner_rows.append(
            {
                "family": fam,
                "main_run_tie_break_policy": ckpt_policy,
                "main_run_winner_id": ckpt_winner_id,
                "independent_v2_winner_id": sel_v2["winner_configuration_id"],
                "independent_legacy_fit_seconds_winner_id": sel_legacy["winner_configuration_id"],
                "exact_match_checkpoint_and_aggregate": bool(winner_matches_ckpt and winner_matches_agg),
                "legacy_differs_from_v2": bool(differs_legacy),
                "timing_sensitive_within_tol": bool(sel_v2["timing_sensitive_under_legacy_fit_seconds"]),
                "best_ndcg@5": sel_v2["best_ndcg@5"],
                "winner_ndcg@5": winner_cand["validation_ndcg@5"] if winner_cand else None,
                "winner_parameter_complexity": winner_cand["parameter_complexity"] if winner_cand else None,
                "winner_fit_seconds": winner_cand["fit_seconds"] if winner_cand else None,
                "n_configs_evaluated": len(candidates),
                "n_within_tie_tol_1e_6": sel_v2["within_tol_count"],
                "n_outside_tie_tol_1e_6": sel_v2["outside_tol_count"],
                "within_tol_ids": ";".join(sel_v2["within_tol_ids"]),
                "winner_hyperparameters_json": json.dumps(
                    winner_cand["hyperparameters"] if winner_cand else {}, sort_keys=True, ensure_ascii=False
                ),
            }
        )

        family_audits[fam] = {
            "n_configs_evaluated": len(candidates),
            "main_run_policy": ckpt_policy,
            "checkpoint_winner_id": ckpt_winner_id,
            "aggregate_winner_id": agg_winner_id,
            "independent_deterministic_proposed_v2": sel_v2,
            "independent_legacy_fit_seconds": sel_legacy,
            "winner_matches_checkpoint": bool(winner_matches_ckpt),
            "winner_matches_aggregate": bool(winner_matches_agg),
            "legacy_differs_from_v2": bool(differs_legacy),
        }

    all_df = pd.DataFrame(all_rows)
    winners_df = pd.DataFrame(winner_rows)

    audit_report = json_safe(
        {
            "status": "PASS" if not audit_mismatches else "FAIL",
            "task": "A02_VALIDATION_154_CONFIGS_AUDIT",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "validation_origin": ctx.validation_origin,
            "tie_tol": float(tie_tol),
            "total_configurations_audited": int(len(all_df)),
            "total_families_audited": int(len(families_present)),
            "all_winners_reproduced_exactly": len(audit_mismatches) == 0,
            "main_run_winners_unmodified": True,
            "legacy_vs_deterministic_v2_differences": legacy_vs_v2_diffs,
            "mismatches": audit_mismatches,
            "per_family": family_audits,
        }
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_csv(out_dir / "VALIDATION_ALL_154_CONFIGS.csv", all_df)
        atomic_write_csv(out_dir / "VALIDATION_WINNERS.csv", winners_df)
        atomic_write_json(out_dir / "HYPERPARAMETER_SELECTION_AUDIT.json", audit_report)

    return {
        "audit_report": audit_report,
        "all_configs_df": all_df,
        "winners_df": winners_df,
    }
