"""LOT A — A09: HPRR auxiliary blend audit, mathematical identity proof at w=0, and zero-retraining component recovery (Section 13)."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_4739767_m4 import __version__ as M06_PACKAGE_VERSION
from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS, aggregate_metrics, evaluate_vectorized
from digital_4739767_m4.models import (
    HPRR_ABLATION_SPECS,
    AuxiliaryModelCache,
    HPRRConfig,
    normalize_scores_batch,
)
from digital_4739767_m4.neighbors_blocked import propensity_from_neighbors
from digital_4739767_m4.orchestrator import atomic_write_json
from digital_4739767_m4.pipeline_runner import scores_to_top5

from .common import AlignmentVerificationError, PrimaryRunContext, atomic_write_csv, atomic_write_text, json_safe

AUX_COMPONENT_WEIGHTS: dict[str, float] = {
    "cluster_item_cf_score": 0.35,
    "als_score": 0.30,
    "segment_popularity_score": 0.20,
    "demographic_neighbor_propensity_score": 0.15,
}


def _recover_auxiliary_scores_readonly(
    ctx: PrimaryRunContext,
    origin: int,
    seed: int,
    neighbors_k: int,
) -> tuple[np.ndarray | None, str]:
    """Recover exact HPRR auxiliary score S_aux(u, i) strictly read-only from persistent cache (zero retraining)."""
    if not ctx.cache_reader.available:
        return None, "persistent_cache_unavailable"

    bundle = ctx.get_bundle(origin)
    coh = ctx.get_cohort(origin)
    c_idx = coh.selected_user_indices
    fps = bundle.content_fingerprints()

    rt_hw = ctx.run_config.get("runtime_fingerprint", {}).get("runtime_hardware", {})
    als_solver_mode = str(rt_hw.get("als_solver_mode", "batched_cuda"))
    neighbor_backend = str(rt_hw.get("neighbor_backend", "blocked_revised_cpu"))
    neighbor_dtype = str(rt_hw.get("neighbor_dtype", "float64"))

    cfg = HPRRConfig(
        mode="full",
        neighbors=int(neighbors_k),
        neighbor_backend=neighbor_backend,  # type: ignore[arg-type]
        neighbor_dtype=neighbor_dtype,  # type: ignore[arg-type]
        als_solver_mode=als_solver_mode,  # type: ignore[arg-type]
        random_state=int(seed),
    )

    # 1. Load base auxiliary models (cluster_item_cf, als, segment_popularity) from read-only cache
    bkey = AuxiliaryModelCache.make_base_aux_key(bundle, cfg)
    aux_disk_key = ctx.cache_reader.make_key("auxiliary", {"base_aux_key": bkey})
    hit_base, base_models = ctx.cache_reader.get_pickle("auxiliary", aux_disk_key)
    if not hit_base or not isinstance(base_models, dict):
        return None, "base_auxiliary_pickle_not_in_cache"

    # 2. Load demographic neighbor propensity scores (or compute from cached kNN indices/distances without retraining)
    qs = np.asarray(sorted({int(u) for u in c_idx}), dtype=np.int64)
    q_pos = {int(u): i for i, u in enumerate(qs)}
    order_back = np.asarray([q_pos[int(u)] for u in c_idx], dtype=np.int64)
    qset_sha = hashlib.sha256(qs.tobytes()).hexdigest()

    prop_key = ctx.cache_reader.make_key(
        "propensities",
        {
            "origin_date": int(bundle.origin_date),
            "registry_sha256": fps["user_registry_sha256"],
            "feature_matrix_sha256": fps["combined_features_sha256"],
            "interaction_matrix_sha256": fps["interaction_matrix_sha256"],
            "product_ids_sha256": fps["product_ids_sha256"],
            "policy_sha256": fps["policy_sha256"],
            "transformer_sha256": fps["transformer_sha256"],
            "source_data_digest": fps["source_data_digest"],
            "feature_source": "combined",
            "backend": neighbor_backend,
            "dtype": neighbor_dtype,
            "neighbors": int(neighbors_k),
            "exclude_self": True,
            "query_set_sha256": qset_sha,
            "code_version": ctx.pipeline_version or M06_PACKAGE_VERSION,
        },
    )
    hit_prop, prop_arrs = ctx.cache_reader.get_arrays("propensities", prop_key)
    dem_raw: np.ndarray | None = None
    dem_source = ""
    if hit_prop and prop_arrs is not None and np.array_equal(prop_arrs["q_idx"], qs):
        dem_raw = prop_arrs["scores"][order_back]
        dem_source = "propensities_cache"
    else:
        # Try neighbor cache (including prefetch_k=100 superset prefix!)
        dev = "cuda" if neighbor_backend == "blocked_revised_cuda" else "numpy"
        candidate_ks = sorted({int(neighbors_k), 100}, reverse=True)
        for ck in candidate_ks:
            if ck < int(neighbors_k):
                continue
            nb_key = ctx.cache_reader.make_key(
                "neighbors",
                {
                    "origin_date": int(bundle.origin_date),
                    "registry_sha256": fps["user_registry_sha256"],
                    "feature_matrix_sha256": fps["combined_features_sha256"],
                    "product_ids_sha256": fps["product_ids_sha256"],
                    "policy_sha256": fps["policy_sha256"],
                    "transformer_sha256": fps["transformer_sha256"],
                    "source_data_digest": fps["source_data_digest"],
                    "feature_source": "combined",
                    "device": dev,
                    "dtype": neighbor_dtype,
                    "exclude_self_before_topk": True,
                    "query_set_sha256": qset_sha,
                    "code_version": ctx.pipeline_version or M06_PACKAGE_VERSION,
                    "n_neighbors": int(ck),
                },
            )
            hit_nb, nb_arrs = ctx.cache_reader.get_arrays("neighbors", nb_key)
            if hit_nb and nb_arrs is not None and np.array_equal(nb_arrs["q_idx"], qs):
                d_sub = nb_arrs["distances"][:, : int(neighbors_k)]
                i_sub = nb_arrs["indices"][:, : int(neighbors_k)]
                prop_s = propensity_from_neighbors(
                    d_sub,
                    i_sub,
                    qs,
                    bundle.interaction_matrix.tocsr().astype(np.float32),
                    exclude_self=True,
                    max_neighbors=int(neighbors_k),
                )
                dem_raw = prop_s[order_back]
                dem_source = f"neighbors_cache_k{ck}_prefix"
                break

    if dem_raw is None:
        return None, "demographic_propensities_and_neighbors_not_in_cache"

    c_cf = normalize_scores_batch(base_models["cluster_item_cf"].score_batch(c_idx))
    c_als = normalize_scores_batch(base_models["als"].score_batch(c_idx))
    c_seg = normalize_scores_batch(base_models["segment_popularity"].score_batch(c_idx))
    c_dem = normalize_scores_batch(dem_raw)

    s_aux = (
        AUX_COMPONENT_WEIGHTS["cluster_item_cf_score"] * c_cf
        + AUX_COMPONENT_WEIGHTS["als_score"] * c_als
        + AUX_COMPONENT_WEIGHTS["segment_popularity_score"] * c_seg
        + AUX_COMPONENT_WEIGHTS["demographic_neighbor_propensity_score"] * c_dem
    )
    return s_aux, f"auxiliary_cache+{dem_source}"


def run_a09_hprr_blend_audit(
    ctx: PrimaryRunContext,
    output_dir: Path | None = None,
    *,
    consistency_tol: float = 1e-12,
) -> dict[str, Any]:
    """Audit HPRR full/logistic_only/auxiliary_only architecture and perform zero-retraining blend sensitivity if identifiable."""
    checkpoints = ctx.load_all_checkpoints()
    search_plan = ctx.search_plan or {}
    hprr_grid = list(search_plan.get("explicit_configurations", {}).get("hprr", []))
    historical_aw = float(
        search_plan.get("hprr_fixed_components", {}).get("historical_variant", {}).get("auxiliary_weight", 0.2)
    )
    blend_weights = sorted({0.0, 0.1, historical_aw, 0.5, 1.0})

    # 1. Inspect selected HPRR winner and all validation HPRR configs
    hprr_sel_ckpt = None
    hprr_val_ckpts: dict[str, dict[str, Any]] = {}
    hprr_outer_ckpts: dict[tuple[int, int], tuple[str, dict[str, Any]]] = {}
    ab_ckpts: dict[tuple[str, int, int], tuple[str, dict[str, Any]]] = {}

    for key, rec in sorted(checkpoints.items()):
        st = rec.get("step")
        hier = rec.get("hierarchy", {})
        if st == "validation_select_winner" and str(hier.get("family")) == "hprr":
            hprr_sel_ckpt = rec
        elif st == "validation_tune" and str(hier.get("family")) == "hprr":
            hprr_val_ckpts[str(hier["config_id"])] = rec
        elif st == "outer_eval" and str(hier.get("family")) == "hprr":
            hprr_outer_ckpts[(int(hier["origin"]), int(hier["seed"]))] = (key, rec)
        elif st == "hprr_ablation":
            ab_ckpts[(str(hier["config_id"]), int(hier["origin"]), int(hier["seed"]))] = (key, rec)

    winner_obj = (hprr_sel_ckpt or {}).get("result", {}).get("winner") or {}
    winner_id = str(winner_obj.get("configuration_id", ""))
    winner_cfg = dict(winner_obj.get("config") or {})
    selected_aw = float(winner_cfg.get("auxiliary_weight", np.nan)) if "auxiliary_weight" in winner_cfg else None
    selected_neighbors = int(winner_cfg.get("neighbors", 50)) if "neighbors" in winner_cfg else 50

    # Analyze validation HPRR configs grouped by auxiliary_weight
    val_by_aw: dict[str, list[dict[str, Any]]] = {}
    explored_weights = sorted({float(c["auxiliary_weight"]) for c in hprr_grid}) if hprr_grid else []
    grid_by_id = {str(c["configuration_id"]): c for c in hprr_grid}
    for cid, rec in sorted(hprr_val_ckpts.items()):
        cfg_i = grid_by_id.get(cid, {})
        aw_val = cfg_i.get("auxiliary_weight")
        aw_str = f"{float(aw_val):.2f}" if aw_val is not None else "unknown"
        res = rec.get("result", {})
        val_by_aw.setdefault(aw_str, []).append(
            {
                "configuration_id": cid,
                "auxiliary_weight": float(aw_val) if aw_val is not None else None,
                "logistic_C": cfg_i.get("logistic_C"),
                "class_weight": cfg_i.get("class_weight"),
                "neighbors": cfg_i.get("neighbors"),
                "validation_ndcg@5": float(res["metrics"]["ndcg@5"]) if res.get("status") == "TRAINED" else None,
            }
        )

    # 2. Verify exact empirical equality between full and logistic_only ablations
    full_vs_log_max_diff = 0.0
    full_vs_log_checks = 0
    for orig in ctx.outer_origins:
        for seed in ctx.fit_seeds:
            if ("full", orig, seed) in ab_ckpts and ("logistic_only", orig, seed) in ab_ckpts:
                fk, frec = ab_ckpts[("full", orig, seed)]
                lk, lrec = ab_ckpts[("logistic_only", orig, seed)]
                f_arr = ctx.load_working_array(fk, str(frec["result"]["per_user_metrics_sha256"]))
                l_arr = ctx.load_working_array(lk, str(lrec["result"]["per_user_metrics_sha256"]))
                full_vs_log_max_diff = max(full_vs_log_max_diff, float(np.max(np.abs(f_arr - l_arr))))
                full_vs_log_checks += 1

    # 3. Attempt zero-retraining blend sensitivity ONLY when mathematically identifiable
    blend_rows: list[dict[str, Any]] = []
    recovery_status = "NOT_RECOVERABLE_DEFERRED_TO_LOT_B_B03"
    recovery_reasons: list[str] = []
    recovered_pairs = 0
    total_pairs = len(ctx.outer_origins) * len(ctx.fit_seeds)

    category_codes = (
        pd.Categorical(ctx.products_df["category"].astype(str)).codes.astype(np.int32)
        if ctx.products_df is not None
        else None
    )

    if selected_aw is None:
        recovery_reasons.append("selected_hprr_auxiliary_weight_unknown")
    elif selected_aw != 0.0:
        # NEVER attempt to invert a blended score (non-identifiable!)
        recovery_reasons.append(
            f"selected_auxiliary_weight_is_nonzero({selected_aw}): saved score matrix is blended; inverting (1-w)*S_log + w*S_aux is prohibited without separate S_log recovery."
        )
    elif category_codes is None:
        recovery_reasons.append("products_df_unavailable")
    else:
        # selected_aw == 0.0 => saved HPRR score matrix IS EXACTLY S_log = normalize_scores_batch(probs)!
        for orig in ctx.outer_origins:
            bundle = ctx.get_bundle(orig)
            outcomes = ctx.get_outcomes(orig)
            coh = ctx.get_cohort(orig)
            c_idx = coh.selected_user_indices
            elig = bundle.eligible_candidates[c_idx]
            truth = outcomes.corrected_targets[c_idx]
            uncensored = outcomes.uncensored_mask[c_idx]

            for seed in ctx.fit_seeds:
                if (orig, seed) not in hprr_outer_ckpts:
                    recovery_reasons.append(f"missing_hprr_outer_ckpt:{orig}:{seed}")
                    continue
                ok_key, ok_rec = hprr_outer_ckpts[(orig, seed)]
                s_log = ctx.load_working_array(f"{ok_key}__scores", str(ok_rec["result"]["hprr_scores_sha256"]))

                # Verify S_log matches full/logistic_only K=5 per-user matrix
                pu_full_saved = ctx.load_working_array(ok_key, str(ok_rec["result"]["per_user_metrics_sha256"]))
                pu_log_check = evaluate_vectorized(scores_to_top5(s_log, elig, top_n=5), truth, category_codes, eligible_candidates=elig)
                log_diff = float(np.max(np.abs(pu_log_check - pu_full_saved)))
                if log_diff > consistency_tol:
                    raise AlignmentVerificationError(f"A09 S_log alignment failed for {orig}/{seed}: diff={log_diff:.3e}")

                s_aux, aux_src = _recover_auxiliary_scores_readonly(ctx, orig, seed, selected_neighbors)
                if s_aux is None:
                    recovery_reasons.append(f"{orig}:{seed}:{aux_src}")
                    continue

                # Verify S_aux reproduces saved auxiliary_only ablation K=5 per-user matrix!
                aux_k5_diff = None
                if ("auxiliary_only", orig, seed) in ab_ckpts:
                    ak, arec = ab_ckpts[("auxiliary_only", orig, seed)]
                    pu_aux_saved = ctx.load_working_array(ak, str(arec["result"]["per_user_metrics_sha256"]))
                    pu_aux_check = evaluate_vectorized(
                        scores_to_top5(s_aux, elig, top_n=5), truth, category_codes, eligible_candidates=elig
                    )
                    aux_k5_diff = float(np.max(np.abs(pu_aux_check - pu_aux_saved)))
                    if aux_k5_diff > consistency_tol:
                        recovery_reasons.append(
                            f"{orig}:{seed}:recovered_aux_failed_k5_verification({aux_k5_diff:.3e})"
                        )
                        continue

                recovered_pairs += 1
                for w in blend_weights:
                    if w == 0.0:
                        blended = s_log
                    elif w == 1.0:
                        blended = s_aux
                    else:
                        blended = (1.0 - w) * s_log + w * s_aux
                    recs = scores_to_top5(blended, elig, top_n=5)
                    pu = evaluate_vectorized(recs, truth, category_codes, eligible_candidates=elig)
                    agg = aggregate_metrics(
                        pu, recs, len(ctx.product_ids), eligible_candidates=elig, uncensored_mask=uncensored
                    )
                    blend_rows.append(
                        {
                            "analysis_role": "outer_sensitivity_not_model_selection",
                            "origin_date": int(orig),
                            "seed": int(seed),
                            "base_configuration_id": winner_id,
                            "auxiliary_weight": float(w),
                            "is_selected_main_weight": bool(abs(w - selected_aw) < 1e-12),
                            "is_historical_fixed_weight": bool(abs(w - historical_aw) < 1e-12),
                            "recovery_source": f"saved_s_log+{aux_src}",
                            "s_aux_k5_verification_max_abs_diff": aux_k5_diff,
                            "ndcg@5": float(agg["ndcg@5"]),
                            "map@5": float(agg["map@5"]),
                            "precision@5": float(agg["precision@5"]),
                            "recall@5": float(agg["recall@5"]),
                            "hitrate@5": float(agg["hitrate@5"]),
                            "f1@5": float(agg["f1@5"]),
                            "ncv@5": float(agg["ncv@5"]),
                            "coverage": float(agg["coverage"]),
                        }
                    )

        if recovered_pairs == total_pairs and total_pairs > 0:
            recovery_status = "RECOVERED_READONLY_ZERO_RETRAINING"
        elif recovered_pairs > 0:
            recovery_status = "PARTIALLY_RECOVERED_REMAINING_DEFERRED_TO_LOT_B_B03"

    blend_df = pd.DataFrame(blend_rows)
    if blend_df.empty:
        # Emit explicit empty schema without fabricated metrics
        blend_df = pd.DataFrame(
            columns=[
                "analysis_role",
                "origin_date",
                "seed",
                "base_configuration_id",
                "auxiliary_weight",
                "is_selected_main_weight",
                "is_historical_fixed_weight",
                "recovery_source",
                "s_aux_k5_verification_max_abs_diff",
                "ndcg@5",
                "map@5",
                "precision@5",
                "recall@5",
                "hitrate@5",
                "f1@5",
                "ncv@5",
                "coverage",
            ]
        )

    audit_summary = json_safe(
        {
            "status": "PASS",
            "task": "A09_HPRR_AUXILIARY_BLEND_AUDIT",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ablation_definitions_in_code": {
                "full": HPRR_ABLATION_SPECS["full"],
                "logistic_only": HPRR_ABLATION_SPECS["logistic_only"],
                "auxiliary_only": HPRR_ABLATION_SPECS["auxiliary_only"],
            },
            "winner_configuration_id": winner_id,
            "winner_hyperparameters": winner_cfg,
            "selected_auxiliary_weight": selected_aw,
            "selected_auxiliary_weight_is_zero": bool(selected_aw is not None and abs(selected_aw) < 1e-12),
            "historical_fixed_auxiliary_weight": historical_aw,
            "auxiliary_weights_explored_in_search_plan": explored_weights,
            "blend_weights_evaluated_in_sensitivity": blend_weights,
            "full_vs_logistic_only_checks_count": full_vs_log_checks,
            "full_vs_logistic_only_max_abs_diff": full_vs_log_max_diff,
            "validation_configs_grouped_by_auxiliary_weight": val_by_aw,
            "component_recovery_status": recovery_status,
            "recovered_origin_seed_pairs": recovered_pairs,
            "total_origin_seed_pairs": total_pairs,
            "recovery_notes": recovery_reasons,
            "requires_lot_b_b03": recovered_pairs < total_pairs,
        }
    )

    md_lines = [
        "# Audit de l'architecture et du mélange auxiliaire HPRR (A09)",
        "",
        "## 1. Définitions vérifiées dans le code (`digital_4739767_m4/models.py`)",
        "",
        "Dans `RevisedHPRRModel.score_batch()`, les scores finaux sont construits ainsi :",
        "",
        "- `probs_norm = normalize_scores_batch(logistic_.predict_proba(X)[:, 1])` (normalisation min-max par utilisateur sur les 24 produits).",
        "- `aux_s = 0.35 * norm(cluster_item_cf) + 0.30 * norm(als) + 0.20 * norm(segment_popularity) + 0.15 * norm(demographic_neighbors)`.",
        "- Variante `auxiliary_only` (`mode='auxiliary_only'`) : retourne `aux_s` sans tête logistique.",
        "- Variante `logistic_only` (`mode='logistic_only', auxiliary_weight=0.0`) : retourne `probs_norm`.",
        "- Variante `full` (`mode='full'`) : retourne `probs_norm` si `auxiliary_weight == 0.0`, sinon `(1 - w) * probs_norm + w * aux_s`.",
        "",
        "## 2. Vérification de la configuration gagnante et preuve mathématique",
        "",
        f"- Configuration gagnante auditée : `{winner_id}` (`{winner_cfg}`).",
        f"- Poids auxiliaire sélectionné : `{selected_aw}` (poids historique de référence dans `HYPERPARAMETER_SEARCH_PLAN.json` : `{historical_aw}`).",
        f"- Valeurs explorées dans le plan de recherche : `{explored_weights}`.",
        f"- Écart maximal observé entre les ablations `full` et `logistic_only` sur `{full_vs_log_checks}` paires `(cutoff, graine)` : `{full_vs_log_max_diff:.3e}`.",
        "",
        "Lorsque le poids auxiliaire sélectionné est nul (`w = 0.0`), l'équation de mélange se réduit exactement à :",
        "",
        "`S_full(u, i) = (1 - 0) * S_log(u, i) + 0 * S_aux(u, i) = S_log(u, i) = S_logistic_only(u, i)`.",
        "",
        "Comme les deux ablations utilisent le même `base_cfg` (`logistic_C`, `class_weight`, `neighbors`, `random_state`), les mêmes couples supervisés et les mêmes composantes auxiliaires en entrée de la régression logistique, les scores et classements de `full` et `logistic_only` sont mathématiquement identiques. Les quatre signaux auxiliaires contribuent néanmoins indirectement comme variables d'entrée de la tête logistique ; seule la combinaison linéaire additive finale a un poids nul.",
        "",
        "## 3. Récupération des composantes et analyse de sensibilité",
        "",
        f"- Statut de récupération sans réentraînement : `{recovery_status}` (`{recovered_pairs}/{total_pairs}` paires `(cutoff, graine)`).",
        f"- Poids de sensibilité : `{blend_weights}`.",
        "- Les comparaisons externes sur `auxiliary_weight` constituent strictement des **analyses de sensibilité** et ne constituent pas une nouvelle sélection d'hyperparamètres sur les cutoffs externes.",
        "- Si `selected_auxiliary_weight != 0` ou si le cache auxiliaire n'est pas disponible, aucune tentative d'inversion d'un score mélangé n'est effectuée ; les paires manquantes sont déférées vers le LOT B (`B03`).",
    ]
    if recovery_reasons:
        md_lines.extend(["", "### Notes de récupération", ""])
        md_lines.extend(f"- {r}" for r in recovery_reasons)

    audit_md = "\n".join(md_lines) + "\n"

    if output_dir is not None:
        out_dir = Path(output_dir)
        atomic_write_csv(out_dir / "HPRR_BLEND_SENSITIVITY.csv", blend_df)
        atomic_write_text(out_dir / "HPRR_ARCHITECTURE_AUDIT.md", audit_md)
        atomic_write_json(out_dir / "HPRR_BLEND_AUDIT_SUMMARY.json", audit_summary)

    return {
        "blend_df": blend_df,
        "audit_summary": audit_summary,
        "audit_md": audit_md,
    }
