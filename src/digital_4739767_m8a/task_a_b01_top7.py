"""Mission 08-A — Task A: Ownership-History GBDT (ownership_gbdt_14) K=7 completion, mandatory K=5 gate (<=1e-12), and 9-model benchmark."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4.evaluation import (
    RELEVANCE_AND_VARIETY_METRICS,
    evaluate_independent_scalar,
    evaluate_vectorized,
)
from digital_4739767_m4.negative_sampling import (
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
)
from digital_4739767_m4.orchestrator import atomic_write_json, sha256_file
from digital_4739767_m4.pipeline_runner import (
    mature_training_origins_for_cutoff,
    scores_to_top5,
)
from digital_4739767_m7c.a04_top7_metrics import (
    _summarize_top7_matrix,
    evaluate_independent_scalar_at_k,
    evaluate_vectorized_at_k,
    scores_to_topk,
)
from digital_4739767_m7c.b01_ownership_gbdt import (
    OwnershipHistoryGBDTRanker,
    OwnershipHistorySnapshot,
)

from .common import (
    K5_CONSISTENCY_TOL,
    MAX_B01_REFITS,
    NINE_MODEL_FAMILIES,
    OWNERSHIP_GBDT_14_CONFIG,
    SCALAR_ORACLE_TOL,
    AlignmentVerificationError,
    B01ArtifactLoader,
    K5ConsistencyGateError,
    Mission08AStageManager,
    PrimaryRunContext,
    assert_disjoint_path,
    atomic_write_csv,
    atomic_write_text,
    json_safe,
    verify_ownership_gbdt_14_config,
)

KAGGLE_NON_COMPARABLE_NOTICE = (
    "MAP@7 under this protocol is NOT directly comparable to the Kaggle Santander leaderboard: "
    "4-month horizon vs 1-month, strict ownership-only 3-state candidate mask, and P3 cutoff cohort."
)

COMPLETE_TOP7_COLUMNS: list[str] = [
    "family",
    "configuration_id",
    "origin_date",
    "seed",
    "aggregation_level",
    "population_scope",
    "source_mission",
    "recovery_source",
    "k5_alignment_max_abs_diff",
    "scalar_oracle_max_abs_diff",
    "n_users",
    "empty_truth_users",
    "precision@7",
    "recall@7",
    "ndcg@7",
    "map@7",
    "hitrate@7",
    "mean_list_length",
    "coverage",
    "between_origin_ndcg7_std",
    "between_origin_map7_std",
    "kaggle_non_comparable_notice",
    "execution_status",
]


def inspect_cat_vocab_across_cutoffs(ctx: PrimaryRunContext) -> dict[str, Any]:
    """Read-only check whether OwnershipHistorySnapshot categorical vocabularies match across validation & outer origins."""
    if ctx.panel_df is None:
        return {"checked": False, "reason": "panel_df_not_loaded"}
    cutoffs = [int(ctx.validation_origin), *[int(o) for o in ctx.outer_origins]]
    vocabs: dict[int, dict[str, dict[str, int]]] = {}
    for orig in cutoffs:
        b = ctx.get_bundle(orig)
        _, v = OwnershipHistorySnapshot.from_panel(ctx.panel_df, b)
        vocabs[orig] = v
    ref_orig = cutoffs[0]
    ref_v = vocabs[ref_orig]
    diffs: dict[str, list[str]] = {}
    for orig in cutoffs[1:]:
        dcols = [col for col in ref_v.keys() if vocabs[orig].get(col) != ref_v.get(col)]
        if dcols:
            diffs[str(orig)] = dcols
    return {
        "checked": True,
        "cutoffs_checked": cutoffs,
        "reference_origin": ref_orig,
        "cat_vocab_identical_across_all_cutoffs": len(diffs) == 0,
        "differing_columns_by_origin": diffs,
    }


def _prime_snapshot_cache_for_origin(
    ctx: PrimaryRunContext,
    snapshot_cache: dict[int, OwnershipHistorySnapshot],
    panel_dates: list[int],
    origin: int,
) -> None:
    """Deterministically populate snapshot_cache for origin + mature training origins (zero model fits, resume-invariant)."""
    if ctx.panel_df is None:
        raise RuntimeError("panel_df is required to build OwnershipHistorySnapshot.")
    eval_bundle = ctx.get_bundle(origin)
    if origin in snapshot_cache:
        cat_vocab = None
    else:
        snap_inf, cat_vocab = OwnershipHistorySnapshot.from_panel(ctx.panel_df, eval_bundle)
        snapshot_cache[origin] = snap_inf

    mature = mature_training_origins_for_cutoff(panel_dates, origin, ctx.horizon_months)
    for mo in sorted(int(o) for o in mature):
        if mo not in snapshot_cache:
            b_mo = ctx.get_bundle(mo)
            snap_mo, _ = OwnershipHistorySnapshot.from_panel(ctx.panel_df, b_mo, cat_vocab=cat_vocab)
            snapshot_cache[mo] = snap_mo


def _save_private_score_matrix(path: Path, scores: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    marker = path.parent / "PRIVATE_SCORES_DO_NOT_EXPORT.txt"
    if not marker.is_file():
        atomic_write_text(
            marker,
            "PRIVATE INDIVIDUAL SCORE MATRICES (Mission 08-A). NEVER EXPORT OR TRANSFER OUTSIDE ENSET.\n",
        )
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    np.save(tmp, np.asarray(scores, dtype=np.float64))
    os.replace(tmp, path)
    return sha256_file(path)


def merge_nine_model_top7_benchmark(
    b01_top7_rows: list[dict[str, Any]],
    *,
    m07c_a04_top7_csv: Path | None = None,
    m07c_b03_top7_csv: Path | None = None,
    outer_origins: list[int] | None = None,
    fit_seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Build a strictly homogeneous Top-7 benchmark table covering all 9 models, P3 & adopter-conditional."""
    origins_expected = [int(o) for o in (outer_origins or [20151128, 20151228, 20160128])]
    seeds_expected = [str(int(s)) for s in (fit_seeds or [42, 123, 2026])]
    metric_cols = ["precision@7", "recall@7", "ndcg@7", "map@7", "hitrate@7", "mean_list_length", "coverage"]

    # Collect per_seed rows with priority: 07-C/A04 > 07-C/B03 > 08-A/TaskA (only ownership_history_gbdt comes from 08-A)
    per_seed_map: dict[tuple[str, int, str, str], dict[str, Any]] = {}

    def _ingest_csv(csv_path: Path | None, source_mission: str, overwrite_existing: bool = False) -> None:
        if csv_path is None or not Path(csv_path).is_file():
            return
        df = pd.read_csv(csv_path)
        if df.empty or "aggregation_level" not in df.columns:
            return
        sub = df.loc[df["aggregation_level"].astype(str) == "per_seed"]
        for _, r in sub.iterrows():
            fam = str(r["family"])
            orig = int(r["origin_date"])
            seed_s = str(r["seed"])
            pop = str(r["population_scope"])
            key = (fam, orig, seed_s, pop)
            if key in per_seed_map and not overwrite_existing:
                continue
            row = {
                "family": fam,
                "configuration_id": str(r.get("configuration_id", "")),
                "origin_date": str(orig),
                "seed": seed_s,
                "aggregation_level": "per_seed",
                "population_scope": pop,
                "source_mission": source_mission,
                "recovery_source": str(r.get("recovery_source", "")),
                "k5_alignment_max_abs_diff": float(r["k5_alignment_max_abs_diff"])
                if pd.notna(r.get("k5_alignment_max_abs_diff"))
                else None,
                "scalar_oracle_max_abs_diff": float(r["scalar_oracle_max_abs_diff"])
                if pd.notna(r.get("scalar_oracle_max_abs_diff"))
                else None,
                "n_users": int(r["n_users"]),
                "empty_truth_users": int(r["empty_truth_users"]),
                **{mc: float(r[mc]) for mc in metric_cols},
                "between_origin_ndcg7_std": None,
                "between_origin_map7_std": None,
                "kaggle_non_comparable_notice": KAGGLE_NON_COMPARABLE_NOTICE,
                "execution_status": "COMPLETED",
            }
            per_seed_map[key] = row

    _ingest_csv(m07c_a04_top7_csv, "07-C/A04", overwrite_existing=False)
    _ingest_csv(m07c_b03_top7_csv, "07-C/B03", overwrite_existing=False)

    for r in b01_top7_rows:
        if str(r.get("aggregation_level", "")) != "per_seed":
            continue
        key = (str(r["family"]), int(r["origin_date"]), str(r["seed"]), str(r["population_scope"]))
        per_seed_map[key] = {
            "family": str(r["family"]),
            "configuration_id": str(r.get("configuration_id", "ownership_gbdt_14")),
            "origin_date": str(int(r["origin_date"])),
            "seed": str(r["seed"]),
            "aggregation_level": "per_seed",
            "population_scope": str(r["population_scope"]),
            "source_mission": "08-A/TaskA",
            "recovery_source": str(r.get("recovery_source", "")),
            "k5_alignment_max_abs_diff": float(r["k5_alignment_max_abs_diff"]),
            "scalar_oracle_max_abs_diff": float(r["scalar_oracle_max_abs_diff"]),
            "n_users": int(r["n_users"]),
            "empty_truth_users": int(r["empty_truth_users"]),
            **{mc: float(r[mc]) for mc in metric_cols},
            "between_origin_ndcg7_std": None,
            "between_origin_map7_std": None,
            "kaggle_non_comparable_notice": KAGGLE_NON_COMPARABLE_NOTICE,
            "execution_status": "COMPLETED",
        }

    # Build deterministic ordered rows: per_seed -> seed_mean (per origin) -> pooled_3_origins_mean
    present_families = sorted(
        {k[0] for k in per_seed_map.keys()},
        key=lambda f: (NINE_MODEL_FAMILIES.index(f) if f in NINE_MODEL_FAMILIES else 999, f),
    )

    out_rows: list[dict[str, Any]] = []
    for fam in present_families:
        for pop in ("p3_all", "adopter_conditional"):
            origin_seed_means: list[dict[str, Any]] = []
            for orig in origins_expected:
                seed_bucket = []
                for seed_s in seeds_expected:
                    rec = per_seed_map.get((fam, orig, seed_s, pop))
                    if rec is not None:
                        out_rows.append(rec)
                        seed_bucket.append(rec)
                if len(seed_bucket) == len(seeds_expected):
                    sm_row = {
                        "family": fam,
                        "configuration_id": seed_bucket[0]["configuration_id"],
                        "origin_date": str(orig),
                        "seed": f"mean_{len(seeds_expected)}_seeds",
                        "aggregation_level": "seed_mean",
                        "population_scope": pop,
                        "source_mission": ";".join(sorted({r["source_mission"] for r in seed_bucket})),
                        "recovery_source": ";".join(sorted({r["recovery_source"] for r in seed_bucket})),
                        "k5_alignment_max_abs_diff": float(
                            max(
                                r["k5_alignment_max_abs_diff"]
                                for r in seed_bucket
                                if r["k5_alignment_max_abs_diff"] is not None
                            )
                        )
                        if any(r["k5_alignment_max_abs_diff"] is not None for r in seed_bucket)
                        else None,
                        "scalar_oracle_max_abs_diff": float(
                            max(
                                r["scalar_oracle_max_abs_diff"]
                                for r in seed_bucket
                                if r["scalar_oracle_max_abs_diff"] is not None
                            )
                        )
                        if any(r["scalar_oracle_max_abs_diff"] is not None for r in seed_bucket)
                        else None,
                        "n_users": int(seed_bucket[0]["n_users"]),
                        "empty_truth_users": int(seed_bucket[0]["empty_truth_users"]),
                        **{mc: float(np.mean([r[mc] for r in seed_bucket])) for mc in metric_cols},
                        "between_origin_ndcg7_std": None,
                        "between_origin_map7_std": None,
                        "kaggle_non_comparable_notice": KAGGLE_NON_COMPARABLE_NOTICE,
                        "execution_status": "COMPLETED",
                    }
                    out_rows.append(sm_row)
                    origin_seed_means.append(sm_row)

            if len(origin_seed_means) == len(origins_expected):
                pooled_row = {
                    "family": fam,
                    "configuration_id": origin_seed_means[0]["configuration_id"],
                    "origin_date": ";".join(str(o) for o in origins_expected),
                    "seed": f"mean_{len(seeds_expected)}_seeds",
                    "aggregation_level": "pooled_3_origins_mean",
                    "population_scope": pop,
                    "source_mission": ";".join(sorted({r["source_mission"] for r in origin_seed_means})),
                    "recovery_source": ";".join(sorted({r["recovery_source"] for r in origin_seed_means})),
                    "k5_alignment_max_abs_diff": float(
                        max(
                            r["k5_alignment_max_abs_diff"]
                            for r in origin_seed_means
                            if r["k5_alignment_max_abs_diff"] is not None
                        )
                    )
                    if any(r["k5_alignment_max_abs_diff"] is not None for r in origin_seed_means)
                    else None,
                    "scalar_oracle_max_abs_diff": float(
                        max(
                            r["scalar_oracle_max_abs_diff"]
                            for r in origin_seed_means
                            if r["scalar_oracle_max_abs_diff"] is not None
                        )
                    )
                    if any(r["scalar_oracle_max_abs_diff"] is not None for r in origin_seed_means)
                    else None,
                    "n_users": int(sum(r["n_users"] for r in origin_seed_means)),
                    "empty_truth_users": int(sum(r["empty_truth_users"] for r in origin_seed_means)),
                    **{mc: float(np.mean([r[mc] for r in origin_seed_means])) for mc in metric_cols},
                    "between_origin_ndcg7_std": float(
                        np.std([r["ndcg@7"] for r in origin_seed_means], ddof=1)
                    )
                    if len(origin_seed_means) > 1
                    else 0.0,
                    "between_origin_map7_std": float(
                        np.std([r["map@7"] for r in origin_seed_means], ddof=1)
                    )
                    if len(origin_seed_means) > 1
                    else 0.0,
                    "kaggle_non_comparable_notice": KAGGLE_NON_COMPARABLE_NOTICE,
                    "execution_status": "COMPLETED",
                }
                out_rows.append(pooled_row)

    if not out_rows:
        return pd.DataFrame(columns=COMPLETE_TOP7_COLUMNS)
    return pd.DataFrame(out_rows)[COMPLETE_TOP7_COLUMNS]


def run_task_a_b01_top7(
    ctx: PrimaryRunContext,
    b01_loader: B01ArtifactLoader,
    output_dir: Path,
    private_scores_dir: Path,
    *,
    protected_paths: list[Path | None] | None = None,
    m07c_a04_top7_csv: Path | None = None,
    m07c_b03_top7_csv: Path | None = None,
    snapshot_cache_mode: str = "auto",
    k5_tol: float = K5_CONSISTENCY_TOL,
    max_allowed_fits: int = MAX_B01_REFITS,
    allow_refit: bool = True,
    max_positive_pairs: int | None = None,
    interrupt_after_steps: int | None = None,
    emit_terminal_progress: bool = False,
) -> dict[str, Any]:
    """Recover or refit strictly ownership_gbdt_14 (<=9 fits), enforce <=1e-12 K=5 gate, compute K=7 + 9-model benchmark."""
    if ctx.panel_df is None or ctx.products_df is None:
        raise RuntimeError("Task A requires panel_df and products_df.")
    verify_ownership_gbdt_14_config(OWNERSHIP_GBDT_14_CONFIG)
    if int(max_allowed_fits) > MAX_B01_REFITS:
        raise ValueError(f"Task A allows at most {MAX_B01_REFITS} fits; requested {max_allowed_fits}.")

    out_dir = Path(output_dir).resolve()
    priv_dir = Path(private_scores_dir).resolve()
    prot = list(protected_paths or []) + [ctx.primary_run_dir, ctx.cache_reader.cache_dir, b01_loader.b01_run_dir]
    assert_disjoint_path(out_dir, prot, label="task_a_output_dir")
    assert_disjoint_path(priv_dir, prot, label="task_a_private_scores_dir")

    # Verify B01 summary config before anything else
    if b01_loader.summary.get("winner_config") is not None:
        verify_ownership_gbdt_14_config(b01_loader.summary["winner_config"])

    detected_cache = b01_loader.detect_b01_snapshot_cache_mode()
    if snapshot_cache_mode == "auto":
        eff_cache_mode = str(detected_cache["recommended_snapshot_cache_mode"])
    elif snapshot_cache_mode in ("continuous_from_val", "outer_only"):
        eff_cache_mode = snapshot_cache_mode
    else:
        raise ValueError(f"Unsupported snapshot_cache_mode: {snapshot_cache_mode!r}")

    vocab_audit = inspect_cat_vocab_across_cutoffs(ctx)
    category_codes = pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
    panel_dates = sorted(int(d) for d in ctx.panel_df["date_int"].unique().tolist())
    n_items = len(ctx.product_ids)
    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    eff_max_pos = max_positive_pairs if max_positive_pairs is not None else rt_hw.get("max_positive_pairs", 50000)
    neg_per_pos = int(rt_hw.get("negatives_per_positive", 4))

    snapshot_cache: dict[int, OwnershipHistorySnapshot] = {}
    if eff_cache_mode == "continuous_from_val":
        _prime_snapshot_cache_for_origin(ctx, snapshot_cache, panel_dates, ctx.validation_origin)

    per_run_consistency: list[dict[str, Any]] = []
    b01_top7_rows: list[dict[str, Any]] = []
    fresh_fits_executed = 0

    with Mission08AStageManager(
        out_dir,
        stage_name="m08a_task_a_b01_top7",
        protected_paths=prot,
        run_fingerprint={
            "config": OWNERSHIP_GBDT_14_CONFIG,
            "outer_origins": ctx.outer_origins,
            "fit_seeds": ctx.fit_seeds,
            "max_positive_pairs": eff_max_pos,
            "negatives_per_positive": neg_per_pos,
            "snapshot_cache_mode": eff_cache_mode,
            "k5_tol": float(k5_tol),
        },
        interrupt_after_steps=interrupt_after_steps,
        emit_terminal_progress=emit_terminal_progress,
    ) as mgr:
        for orig in ctx.outer_origins:
            # Always prime snapshot_cache deterministically per origin BEFORE checking checkpoints for resume invariance!
            _prime_snapshot_cache_for_origin(ctx, snapshot_cache, panel_dates, orig)

            eval_bundle = ctx.get_bundle(orig)
            eval_outcomes = ctx.get_outcomes(orig)
            coh = ctx.get_cohort(orig)
            exp_coh_sha = ctx.get_expected_cohort_sha256(orig) or coh.cohort_sha256
            if coh.cohort_sha256 != exp_coh_sha:
                raise AlignmentVerificationError(
                    f"Task A cohort_sha256 mismatch at origin {orig}: actual={coh.cohort_sha256}, expected={exp_coh_sha}."
                )
            c_idx = coh.selected_user_indices
            elig = eval_bundle.eligible_candidates[c_idx]
            truth = eval_outcomes.corrected_targets[c_idx]

            # Verify customer ordering matches bundle index alignment
            ordered_cids = tuple(eval_bundle.customer_ids[int(i)] for i in c_idx)
            if ordered_cids != coh.selected_customer_ids:
                raise AlignmentVerificationError(f"Customer ID ordering mismatch against AsOfBundle at origin {orig}.")

            mature_origins = mature_training_origins_for_cutoff(panel_dates, orig, ctx.horizon_months)
            origin_pairs = [(ctx.get_bundle(mo), ctx.get_outcomes(mo)) for mo in mature_origins]
            sup_bundles = {mo: b for (b, _), mo in zip(origin_pairs, mature_origins)}

            for seed in ctx.fit_seeds:
                step_id = f"task_a_b01_orig_{orig}_cfg_ownership_gbdt_14_seed_{seed}"
                score_path = priv_dir / f"b01_ownership_gbdt_14_orig_{orig}_seed_{seed}_scores.npy"

                # Load and verify B01 K=5 reference matrix BEFORE fitting or reusing!
                pu_b01, b01_meta = b01_loader.load_verified_k5_per_user_matrix(
                    orig,
                    seed,
                    expected_cohort_sha256=exp_coh_sha,
                    expected_n_users=len(c_idx),
                )

                def _execute_one(
                    _orig: int = orig,
                    _seed: int = seed,
                    _pu_b01: np.ndarray = pu_b01,
                    _b01_meta: dict[str, Any] = b01_meta,
                    _score_path: Path = score_path,
                ) -> dict[str, Any]:
                    nonlocal fresh_fits_executed
                    pre = b01_loader.find_existing_scores_or_state(_orig, _seed)
                    fit_seconds = 0.0
                    sup_pair_sha = _b01_meta["supervised_pair_sha256"]

                    if pre["available"] and pre["kind"] == "score_matrix_npy":
                        scores = np.asarray(np.load(pre["path"], allow_pickle=False), dtype=np.float64)
                        recovery_source = "recovered_existing_b01_scores"
                        was_refitted = False
                    else:
                        if not allow_refit:
                            raise PermissionError(
                                f"Pre-existing scores absent for ({_orig}, {_seed}) and refitting is locked."
                            )
                        if fresh_fits_executed >= int(max_allowed_fits):
                            raise RuntimeError(
                                f"Refit budget exceeded: attempted fit #{fresh_fits_executed + 1} > max_allowed_fits ({max_allowed_fits})."
                            )
                        ns_cfg = NegativeSamplingConfig(
                            mode="corrected_temporal",
                            negatives_per_positive=neg_per_pos,
                            replace=False,
                            distribution="uniform",
                            max_positive_pairs=eff_max_pos,
                            exclude_censored_horizons=True,
                            require_exact_origin_snapshot=True,
                            weighting="unit",
                            random_state=int(_seed),
                        )
                        sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(
                            origin_pairs, ns_cfg, fit_cutoff_date=_orig
                        )
                        sup_pair_sha = str(sup_diag["pair_sha256"])
                        if _b01_meta["supervised_pair_sha256"] and sup_pair_sha != _b01_meta["supervised_pair_sha256"]:
                            raise AlignmentVerificationError(
                                f"Supervised training pairs SHA-256 mismatch vs B01 checkpoint for ({_orig}, {_seed}): "
                                f"actual={sup_pair_sha}, b01={_b01_meta['supervised_pair_sha256']}."
                            )
                        t0 = time.perf_counter()
                        model = OwnershipHistoryGBDTRanker(
                            max_iter=int(OWNERSHIP_GBDT_14_CONFIG["max_iter"]),
                            learning_rate=float(OWNERSHIP_GBDT_14_CONFIG["learning_rate"]),
                            max_leaf_nodes=int(OWNERSHIP_GBDT_14_CONFIG["max_leaf_nodes"]),
                            l2_regularization=float(OWNERSHIP_GBDT_14_CONFIG["l2_regularization"]),
                            min_samples_leaf=int(OWNERSHIP_GBDT_14_CONFIG["min_samples_leaf"]),
                            random_state=int(_seed),
                        ).fit(
                            eval_bundle,
                            ctx.panel_df,
                            sup_pairs,
                            sup_bundles,
                            snapshot_cache=snapshot_cache,
                            strict_corrected_mode=True,
                        )
                        scores = model.score_batch(c_idx)
                        fit_seconds = round(time.perf_counter() - t0, 4)
                        fresh_fits_executed += 1
                        recovery_source = "M08A_targeted_refit_ownership_gbdt_14_k5_verified"
                        was_refitted = True

                    if scores.shape != (len(c_idx), n_items) or not np.isfinite(scores).all():
                        raise AlignmentVerificationError(
                            f"Invalid score matrix for ({_orig}, {_seed}): shape={scores.shape}, expected={(len(c_idx), n_items)}."
                        )

                    # Mandatory fail-fast K=5 consistency gate against verified B01 K=5 per-user matrix!
                    recs5 = scores_to_top5(scores, elig, top_n=5)
                    pu5_new = evaluate_vectorized(recs5, truth, category_codes, eligible_candidates=elig)
                    ora5_new = evaluate_independent_scalar(recs5, truth, category_codes, eligible_candidates=elig)
                    ora5_diff = float(np.max(np.abs(pu5_new - ora5_new)))
                    if ora5_diff > SCALAR_ORACLE_TOL:
                        raise AssertionError(f"K=5 scalar oracle mismatch ({ora5_diff:.3e}) for ({_orig}, {_seed}).")

                    per_user_max_diff = float(np.max(np.abs(pu5_new - _pu_b01)))
                    agg_max_diff = float(np.max(np.abs(pu5_new.mean(axis=0) - _pu_b01.mean(axis=0))))
                    ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")
                    b01_ndcg5 = float(_pu_b01[:, ndcg_col].mean())
                    new_ndcg5 = float(pu5_new[:, ndcg_col].mean())

                    entry_check = {
                        "origin_date": int(_orig),
                        "seed": int(_seed),
                        "configuration_id": "ownership_gbdt_14",
                        "cohort_sha256": exp_coh_sha,
                        "customer_order_verified": True,
                        "b01_k5_npy_sha256": _b01_meta["npy_sha256"],
                        "supervised_pair_sha256": sup_pair_sha,
                        "was_refitted": was_refitted,
                        "fit_seconds": fit_seconds,
                        "recovery_source": recovery_source,
                        "k5_scalar_oracle_max_abs_diff": ora5_diff,
                        "b01_reference_ndcg@5": b01_ndcg5,
                        "recomputed_ndcg@5": new_ndcg5,
                        "k5_per_user_max_abs_diff": per_user_max_diff,
                        "k5_aggregate_max_abs_diff": agg_max_diff,
                        "k5_tolerance": float(k5_tol),
                        "k5_consistency_gate_passed": bool(per_user_max_diff <= float(k5_tol)),
                    }

                    if per_user_max_diff > float(k5_tol):
                        fail_report = json_safe(
                            {
                                "status": "FAIL",
                                "mission": "08-A",
                                "task": "TaskA_B01_K5_CONSISTENCY_GATE",
                                "aborted_immediately": True,
                                "failed_at_origin": int(_orig),
                                "failed_at_seed": int(_seed),
                                "configuration_id": "ownership_gbdt_14",
                                "k5_tolerance": float(k5_tol),
                                "snapshot_cache_mode_used": eff_cache_mode,
                                "cat_vocab_audit": vocab_audit,
                                "completed_checks_before_failure": per_run_consistency,
                                "failing_check": entry_check,
                            }
                        )
                        atomic_write_json(out_dir / "B01_K5_CONSISTENCY_REPORT.json", fail_report)
                        raise K5ConsistencyGateError(
                            f"ABORTED IMMEDIATELY: B01 K=5 consistency gate FAILED at origin={_orig}, seed={_seed}: "
                            f"per_user_max_abs_diff={per_user_max_diff:.3e} > tol={k5_tol:.3e}."
                        )

                    # Save full score matrix strictly in isolated private directory AFTER passing K=5 gate
                    score_sha = _save_private_score_matrix(_score_path, scores)

                    # Compute K=7 metrics with independent scalar oracle matching Mission 07-C A04 conventions
                    recs7 = scores_to_topk(scores, elig, top_k=7)
                    pu7 = evaluate_vectorized_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                    ora7 = evaluate_independent_scalar_at_k(recs7, truth, top_k=7, eligible_candidates=elig)
                    ora7_diff = float(np.max(np.abs(pu7 - ora7)))
                    if ora7_diff > SCALAR_ORACLE_TOL:
                        raise AssertionError(f"K=7 scalar oracle mismatch ({ora7_diff:.3e}) for ({_orig}, {_seed}).")
                    sums_k7 = _summarize_top7_matrix(pu7, recs7, truth, n_items)

                    entry_check["private_score_matrix_filename"] = _score_path.name
                    entry_check["private_score_matrix_sha256"] = score_sha
                    entry_check["private_score_matrix_shape"] = [int(scores.shape[0]), int(scores.shape[1])]
                    entry_check["k7_scalar_oracle_max_abs_diff"] = ora7_diff
                    entry_check["top7_summaries"] = sums_k7
                    return entry_check

                step_res, was_reused = mgr.run_step(step_id, _execute_one, expected_outputs=[score_path])
                check_summary = {k: v for k, v in step_res.items() if k != "top7_summaries"}
                check_summary["checkpoint_reused_on_resume"] = bool(was_reused)
                per_run_consistency.append(check_summary)

                for pop_scope, m_dict in step_res["top7_summaries"].items():
                    b01_top7_rows.append(
                        {
                            "family": "ownership_history_gbdt",
                            "configuration_id": "ownership_gbdt_14",
                            "origin_date": int(orig),
                            "seed": str(seed),
                            "aggregation_level": "per_seed",
                            "population_scope": pop_scope,
                            "recovery_source": step_res["recovery_source"],
                            "k5_alignment_max_abs_diff": float(step_res["k5_per_user_max_abs_diff"]),
                            "scalar_oracle_max_abs_diff": float(step_res["k7_scalar_oracle_max_abs_diff"]),
                            **m_dict,
                        }
                    )

    complete_top7_df = merge_nine_model_top7_benchmark(
        b01_top7_rows,
        m07c_a04_top7_csv=m07c_a04_top7_csv,
        m07c_b03_top7_csv=m07c_b03_top7_csv,
        outer_origins=ctx.outer_origins,
        fit_seeds=ctx.fit_seeds,
    )
    atomic_write_csv(out_dir / "COMPLETE_TOP7_BENCHMARK.csv", complete_top7_df)

    families_in_table = sorted(complete_top7_df["family"].unique().tolist()) if not complete_top7_df.empty else []
    max_k5_diff = max(float(c["k5_per_user_max_abs_diff"]) for c in per_run_consistency) if per_run_consistency else 0.0
    max_k7_ora = max(float(c["k7_scalar_oracle_max_abs_diff"]) for c in per_run_consistency) if per_run_consistency else 0.0
    mean_b01_ndcg5 = float(np.mean([c["b01_reference_ndcg@5"] for c in per_run_consistency])) if per_run_consistency else None
    mean_new_ndcg5 = float(np.mean([c["recomputed_ndcg@5"] for c in per_run_consistency])) if per_run_consistency else None

    k5_report = json_safe(
        {
            "status": "PASS",
            "mission": "08-A",
            "task": "TaskA_B01_K5_CONSISTENCY_GATE",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "configuration_id": "ownership_gbdt_14",
            "frozen_hyperparameters": OWNERSHIP_GBDT_14_CONFIG,
            "outer_origins": [int(o) for o in ctx.outer_origins],
            "fit_seeds": [int(s) for s in ctx.fit_seeds],
            "total_outer_runs_verified": len(per_run_consistency),
            "fresh_fits_executed_this_invocation": int(fresh_fits_executed),
            "max_allowed_fits": int(max_allowed_fits),
            "snapshot_cache_mode_used": eff_cache_mode,
            "b01_snapshot_cache_detection": detected_cache,
            "cat_vocab_audit": vocab_audit,
            "k5_tolerance": float(k5_tol),
            "max_k5_per_user_abs_diff": max_k5_diff,
            "max_k7_scalar_oracle_abs_diff": max_k7_ora,
            "all_k5_gates_passed": all(bool(c["k5_consistency_gate_passed"]) for c in per_run_consistency),
            "mean_b01_reference_ndcg@5": mean_b01_ndcg5,
            "mean_recomputed_ndcg@5": mean_new_ndcg5,
            "private_scores_isolated_dir_name": priv_dir.name,
            "private_scores_excluded_from_export": True,
            "complete_top7_benchmark_families_count": len(families_in_table),
            "complete_top7_benchmark_families": families_in_table,
            "per_run_checks": per_run_consistency,
        }
    )
    atomic_write_json(out_dir / "B01_K5_CONSISTENCY_REPORT.json", k5_report)

    return {
        "k5_report": k5_report,
        "complete_top7_df": complete_top7_df,
    }
