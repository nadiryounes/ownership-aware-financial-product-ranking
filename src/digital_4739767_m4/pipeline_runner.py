"""Full config-driven scientific pipeline runner (Mission 04E final hardened version).

Residual fixes applied over Mission 04C:
- M04D-01: Hardened verify_private_manifest() validating schema, required files, SHA-256,
  file sizes, path safety, non-duplication, internal manifest naming, and direct binding
  between verified paths and loaded data files.
- M04D-03: build_immutable_run_config() hashing search_plan content, data digests, runtime
  hardware/solvers/backends/GRU/policy/cohort/sampling/seeds/families/ablations/policies,
  pipeline code SHA-256, and dependency versions into RunConfig.
- M04D-04: Exhaustive required_steps covering all validation, outer, ablation, policy,
  negative-sampling, and statistics checkpoints + granular scientific_status classification
  (COMPLETED, PARTIALLY_COMPLETED, NOT_TRAINABLE, NOT_EXECUTED, SCIENTIFIC_FAILURE, TECHNICAL_FAILURE).
- M04D-05: Configurable primary_3_seeds vs exploratory_single_seed modes for HPRR ablations
  and MC-NBA/MMR policies, with multi-seed aggregation and paired/clustered inference.
- M04D-06: Consistent Option C GRU min_history_months=2 shared across validation and outer
  evaluation, plus separate frozen-winner sensitivity arms (e.g. min_history_months=3).
- M04D-07: Bounded LRU bundle cache + bounded AuxiliaryModelCache + cgroup/RAM-aware guards.
- M04D-08: Integrated negative-sampling comparison suite (historical vs corrected, with/without
  replacement, non-adopter inclusion, ratios 1/2/4/8) with strict protocol quarantine.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from . import __version__ as PACKAGE_VERSION
from .cohorts import P3CohortDefinition, build_p3_cohort, describe_p3_followup_slices
from .constants import (
    CANONICAL_PRODUCT_IDS as PRODUCT_IDS_24,
    COHORT_SEED,
    FIT_SEEDS,
    OUTER_HORIZON_MONTHS as HORIZON_MONTHS,
    OUTER_ORIGINS_PREREGISTERED as OUTER_ORIGINS,
    REQUIRED_SANTANDER_MANIFEST_FILES,
    STATE_NOT_OWNED,
    STATE_OWNED,
    STATE_UNKNOWN,
    STATISTICS_SEED,
    STATUS_COMPLETED,
    STATUS_NOT_EXECUTED,
    STATUS_NOT_TRAINABLE,
    STATUS_PARTIALLY_COMPLETED,
    STATUS_SCIENTIFIC_FAILURE,
    TUNING_SEED,
    VALIDATION_ORIGIN_PREREGISTERED as VALIDATION_ORIGIN,
    NotTrainableError,
    TemporalLeakageError,
)
from .evaluation import (
    RELEVANCE_AND_VARIETY_METRICS,
    aggregate_metrics,
    average_across_seeds,
    customer_clustered_multi_origin_inference,
    evaluate_independent_scalar,
    evaluate_vectorized,
    holm_adjust,
    paired_inference,
)
from .models import (
    HPRR_ABLATION_SPECS,
    AuxiliaryModelCache,
    ClusterItemCFModel,
    GlobalPopularityModel,
    GradientBoostingRanker,
    HPRRConfig,
    ImplicitALSModel,
    ItemCFModel,
    RevisedHPRRModel,
    SegmentPopularityModel,
    SequentialGRURanker,
    build_hprr_ablation_config,
)
from .negative_sampling import (
    NegativeSamplingConfig,
    sample_historical_repro,
    sample_multi_origin_corrected_temporal,
)
from .orchestrator import (
    ExperimentOrchestrator,
    RunConfig,
    collect_software_versions,
    compute_pipeline_code_sha256,
    sha256_bytes,
    sha256_file,
)
from .parallel_executor import (
    ParallelExecutionPlan,
    configure_blas_threads,
    run_parallel_tasks,
)
from .persistent_cache import PersistentScientificCache
from .telemetry import ProgressTelemetryTracker
from .policies import (
    align_products_to_catalog,
    apply_mc_nba_policy,
    apply_mmr_policy,
    extract_pareto_frontier,
)
from .temporal_panel import (
    STRICT_PRIMARY_POLICY,
    AsOfBundle,
    HorizonOutcomes,
    TransitionPolicy,
    add_months_yyyymmdd,
    build_as_of_bundle,
    continuous_month_calendar,
    extract_horizon_outcomes,
    month_diff,
    sha256_dataframe_exact,
)


HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class PipelineInterruptedForResumeTest(RuntimeError):
    """Controlled interruption raised only when interrupt_after_steps is explicitly requested."""


ALLOWED_FAMILY_CONFIG_KEYS: dict[str, set[str]] = {
    "global_popularity": {"configuration_id", "lookback_months", "time_decay_half_life_months"},
    "segment_popularity": {"configuration_id", "lookback_months", "clusters", "time_decay_half_life_months"},
    "item_cf": {"configuration_id", "lookback_months", "similarity", "shrinkage"},
    "cluster_item_cf": {"configuration_id", "lookback_months", "clusters", "min_cluster_users", "shrinkage"},
    "implicit_als": {"configuration_id", "factors", "alpha", "regularization", "iterations"},
    "hprr": {"configuration_id", "logistic_C", "class_weight", "neighbors", "auxiliary_weight"},
    "gradient_boosting": {
        "configuration_id",
        "implementation",
        "max_iter",
        "learning_rate",
        "max_leaf_nodes",
        "l2_regularization",
    },
    "sequential_gru": {
        "configuration_id",
        "embedding_dim",
        "hidden_dim",
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "batch_size",
    },
}

ALL_MODEL_FAMILIES: tuple[str, ...] = tuple(ALLOWED_FAMILY_CONFIG_KEYS.keys())


def parse_date_to_int(val: str | int) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"Invalid date string: {val!r}")
    return int(s)


def _validate_safe_relative_path(raw_path: Any, field_name: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Manifest field '{field_name}' must be a non-empty relative path string.")
    if "\x00" in raw_path:
        raise ValueError(f"Manifest field '{field_name}' contains null byte.")
    p = Path(raw_path)
    if p.is_absolute() or raw_path.startswith(("/", "\\")):
        raise ValueError(f"Manifest field '{field_name}' must not be an absolute path: {raw_path!r}")
    if ".." in p.parts:
        raise ValueError(f"Manifest field '{field_name}' contains path traversal '..': {raw_path!r}")
    return p


def verify_private_manifest(
    data_root: Path,
    manifest_path: Path,
    required_files: tuple[str, ...] = REQUIRED_SANTANDER_MANIFEST_FILES,
) -> dict:
    """Strictly verify private data manifest schema, required files, path safety, sizes, and SHA-256s (fixes M04D-01).

    Supports both internal archive manifests (PRIVATE_DATA_INTERNAL_MANIFEST.json with member_count)
    and external manifests (PRIVATE_DATA_MANIFEST.json with data_files_included).
    Returns resolved_paths so callers load ONLY verified files.
    """
    root_resolved = Path(data_root).resolve()
    if not root_resolved.is_dir():
        raise FileNotFoundError(f"Private data root directory not found: {root_resolved}")
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"Private data manifest not found: {mpath}")

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in private manifest {mpath}") from exc

    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Private data manifest is empty or not a JSON object.")

    archive_name = manifest.get("archive_name")
    if not isinstance(archive_name, str) or not archive_name.strip():
        raise ValueError("Private manifest missing non-empty 'archive_name'.")

    members = manifest.get("members")
    if not isinstance(members, list) or len(members) == 0:
        raise ValueError("Private manifest 'members' must be a non-empty list.")

    for count_key in ("member_count", "data_files_included"):
        if count_key in manifest:
            if not isinstance(manifest[count_key], int) or manifest[count_key] != len(members):
                raise ValueError(
                    f"Manifest {count_key} ({manifest[count_key]!r}) does not match len(members) ({len(members)})."
                )

    verified_digests: dict[str, str] = {}
    resolved_paths: dict[str, str] = {}
    seen_source_paths: dict[str, str] = {}
    seen_archive_paths: set[str] = set()

    for idx, member in enumerate(members):
        if not isinstance(member, dict):
            raise ValueError(f"Manifest member #{idx} is not a JSON object.")
        src_p = _validate_safe_relative_path(member.get("source_relative_path"), "source_relative_path")
        arch_p = _validate_safe_relative_path(member.get("archive_path"), "archive_path")
        rel = src_p.as_posix()
        arch = arch_p.as_posix()

        expected_sha = member.get("sha256")
        if not isinstance(expected_sha, str) or not HEX64_RE.match(expected_sha):
            raise ValueError(f"Manifest member '{rel}' has invalid sha256: {expected_sha!r}")

        expected_size = member.get("size_bytes")
        if not isinstance(expected_size, int) or expected_size <= 0:
            raise ValueError(f"Manifest member '{rel}' has invalid size_bytes: {expected_size!r}")

        if rel in seen_source_paths:
            raise ValueError(f"Duplicate or contradictory source_relative_path in manifest: '{rel}'.")
        if arch in seen_archive_paths:
            raise ValueError(f"Duplicate archive_path in manifest: '{arch}'.")
        seen_source_paths[rel] = expected_sha
        seen_archive_paths.add(arch)

        cand1 = root_resolved / src_p
        cand2 = root_resolved / arch_p
        target = cand1 if cand1.exists() else cand2
        if not target.is_file():
            raise FileNotFoundError(f"Manifest input missing under {root_resolved}: tried '{rel}' and '{arch}'.")
        if target.is_symlink():
            raise ValueError(f"Refusing symlink inside private data root: {target}")
        target_resolved = target.resolve()
        try:
            target_resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Resolved manifest file escapes data_root: {target_resolved}") from exc

        actual_size = target_resolved.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"File size mismatch for '{rel}': expected {expected_size} bytes, got {actual_size} bytes."
            )
        actual_sha = sha256_file(target_resolved)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for '{rel}': expected {expected_sha}, got {actual_sha}.")
        verified_digests[rel] = actual_sha
        resolved_paths[rel] = str(target_resolved)

    missing_required = [req for req in required_files if req not in verified_digests]
    if missing_required:
        raise ValueError(f"Private manifest missing indispensable pipeline files: {missing_required}")

    return {
        "status": "PASS",
        "manifest_path": str(mpath),
        "manifest_sha256": sha256_file(mpath),
        "archive_name": archive_name,
        "verified_files": len(verified_digests),
        "required_files_verified": list(required_files),
        "digests": verified_digests,
        "resolved_paths": resolved_paths,
    }


def load_products_catalog(
    products_csv: Path,
    expected_product_ids: tuple[str, ...] = PRODUCT_IDS_24,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    df = pd.read_csv(products_csv)
    aligned = align_products_to_catalog(df, expected_product_ids)
    return aligned, tuple(aligned["product_id"].astype(str).tolist())


def normalize_santander_chunk(df: pd.DataFrame, product_ids: tuple[str, ...] = PRODUCT_IDS_24) -> pd.DataFrame:
    """Normalize raw train_ver2.csv columns into canonical internal schema without imputing NaN ownership."""
    out = pd.DataFrame(index=df.index)
    if "ncodpers" in df.columns:
        out["customer_id"] = df["ncodpers"].astype(str).str.strip()
    elif "customer_id" in df.columns:
        out["customer_id"] = df["customer_id"].astype(str).str.strip()
    else:
        raise ValueError("Missing customer identifier column ('ncodpers' or 'customer_id').")

    if "fecha_dato" in df.columns:
        out["date_int"] = df["fecha_dato"].astype(str).str.replace("-", "", regex=False).astype(np.int32)
    elif "date_int" in df.columns:
        out["date_int"] = df["date_int"].astype(np.int32)
    else:
        raise ValueError("Missing date column ('fecha_dato' or 'date_int').")

    age_src = df["age"] if "age" in df.columns else pd.Series(np.nan, index=df.index)
    out["age"] = pd.to_numeric(age_src, errors="coerce")

    sen_col = "antiguedad" if "antiguedad" in df.columns else ("seniority_months" if "seniority_months" in df.columns else None)
    if sen_col is not None:
        sen = pd.to_numeric(df[sen_col], errors="coerce")
        out["seniority_months"] = sen.where(sen >= 0, np.nan)
    else:
        out["seniority_months"] = np.nan

    inc_col = "renta" if "renta" in df.columns else ("income" if "income" in df.columns else None)
    out["income"] = pd.to_numeric(df[inc_col], errors="coerce") if inc_col is not None else np.nan

    for raw_col, canon_col in (
        ("sexo", "gender"),
        ("pais_residencia", "country"),
        ("indrel", "family_status"),
        ("ind_empleado", "activity"),
        ("segmento", "sub_market"),
    ):
        src = raw_col if raw_col in df.columns else (canon_col if canon_col in df.columns else None)
        if src is not None:
            out[canon_col] = df[src].astype(str).str.strip().replace({"nan": np.nan, "NA": np.nan, "": np.nan})
        else:
            out[canon_col] = np.nan

    for pid in product_ids:
        raw_p = f"ind_{pid}_ult1"
        src = raw_p if raw_p in df.columns else (pid if pid in df.columns else None)
        if src is None:
            raise ValueError(f"Missing product column for '{pid}' (expected '{raw_p}' or '{pid}').")
        vals = pd.to_numeric(df[src], errors="coerce")
        invalid_vals = vals.dropna()
        if not invalid_vals.isin([0.0, 1.0]).all():
            raise ValueError(f"Non-binary ownership value detected in column '{src}'.")
        out[pid] = vals.astype(np.float32)

    return out


def load_santander_panel_normalized(
    train_ver2_csv: Path,
    product_ids: tuple[str, ...] = PRODUCT_IDS_24,
    max_date_int: int | None = None,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    usecols_raw = [
        "fecha_dato",
        "ncodpers",
        "age",
        "antiguedad",
        "renta",
        "sexo",
        "pais_residencia",
        "indrel",
        "ind_empleado",
        "segmento",
        *[f"ind_{pid}_ult1" for pid in product_ids],
    ]
    header = pd.read_csv(train_ver2_csv, nrows=0).columns.tolist()
    usecols = [c for c in usecols_raw if c in header] if "ncodpers" in header else None

    chunks: list[pd.DataFrame] = []
    for raw_chunk in pd.read_csv(train_ver2_csv, usecols=usecols, chunksize=chunksize, low_memory=False):
        norm = normalize_santander_chunk(raw_chunk, product_ids=product_ids)
        if max_date_int is not None:
            norm = norm.loc[norm["date_int"] <= int(max_date_int)]
        if not norm.empty:
            chunks.append(norm)
    if not chunks:
        raise ValueError(f"No records loaded from {train_ver2_csv}.")
    return pd.concat(chunks, ignore_index=True)


def generate_synthetic_panel(
    n_users: int = 240,
    n_products: int = 12,
    start_date: int = 20150128,
    end_date: int = 20160528,
    seed: int = 20261130,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    rng = np.random.default_rng(int(seed))
    cal = continuous_month_calendar(start_date, end_date)
    product_ids = tuple(PRODUCT_IDS_24[:n_products]) if n_products <= len(PRODUCT_IDS_24) else tuple(f"prod_{j:02d}" for j in range(n_products))

    categories = ["accounts", "cards", "savings", "loans", "investments", "payroll"]
    prod_rows = []
    for j, pid in enumerate(product_ids):
        prod_rows.append(
            {
                "product_id": pid,
                "category": categories[j % len(categories)],
                "expected_margin": float(20.0 + 15.0 * ((j * 7) % 6)),
                "contact_cost": float(2.0 + (j % 4)),
                "min_age": 18 if j % 5 != 0 else 25,
                "max_age": 75 if j % 4 != 0 else 60,
            }
        )
    products_df = pd.DataFrame(prod_rows)

    n_seg = 4
    user_seg = rng.integers(0, n_seg, size=n_users)
    seg_item_logits = rng.normal(-2.7, 0.7, size=(n_seg, n_products))
    for s in range(n_seg):
        seg_item_logits[s, (s * 2) % n_products] += 1.6
        seg_item_logits[s, (s * 2 + 1) % n_products] += 1.2
    item_base_prob = 1.0 / (1.0 + np.exp(-seg_item_logits))

    ages = rng.integers(19, 78, size=n_users).astype(np.float64)
    seniorities = rng.integers(1, 180, size=n_users).astype(np.float64)
    incomes = rng.lognormal(mean=11.0, sigma=0.6, size=n_users)
    genders = rng.choice(["H", "V"], size=n_users)
    countries = rng.choice(["ES", "FR", "DE"], size=n_users, p=[0.85, 0.10, 0.05])
    fam_status = rng.choice(["1", "99"], size=n_users, p=[0.9, 0.1])
    activities = rng.choice(["N", "A", "B"], size=n_users, p=[0.9, 0.05, 0.05])
    sub_markets = [f"0{int(s % 3) + 1}" for s in user_seg]

    entry_month_idx = np.zeros(n_users, dtype=int)
    if len(cal) >= 4:
        entry_hi = min(5, max(2, len(cal) - 2))
        entry_month_idx[: max(1, n_users // 15)] = rng.integers(1, entry_hi, size=max(1, n_users // 15))
    exit_month_idx = np.full(n_users, len(cal) - 1, dtype=int)
    if len(cal) >= 4:
        churn_count = max(2, n_users // 12)
        exit_lo = min(5, max(1, len(cal) // 3))
        exit_hi = max(exit_lo + 1, len(cal) - 1)
        exit_month_idx[-churn_count:] = rng.integers(exit_lo, exit_hi, size=churn_count)

    state = (rng.random((n_users, n_products)) < 0.14).astype(np.int8)
    rows: list[dict] = []
    for t_idx, d_int in enumerate(cal):
        for u in range(n_users):
            if t_idx < entry_month_idx[u] or t_idx > exit_month_idx[u]:
                continue
            if t_idx > entry_month_idx[u] and t_idx < exit_month_idx[u] and rng.random() < 0.02:
                continue

            if t_idx > entry_month_idx[u]:
                acq_p = item_base_prob[user_seg[u]]
                if ages[u] < 30:
                    acq_p = np.clip(acq_p * 1.15, 0.0, 0.65)
                new_acq = (state[u] == 0) & (rng.random(n_products) < acq_p)
                closures = (state[u] == 1) & (rng.random(n_products) < 0.04)
                state[u] = np.where(new_acq, 1, np.where(closures, 0, state[u])).astype(np.int8)

            rec: dict[str, Any] = {
                "customer_id": f"SYN_{u:06d}",
                "date_int": int(d_int),
                "age": float(ages[u]) if rng.random() > 0.01 else np.nan,
                "seniority_months": float(seniorities[u] + t_idx),
                "income": float(incomes[u]) if rng.random() > 0.05 else np.nan,
                "gender": str(genders[u]),
                "country": str(countries[u]),
                "family_status": str(fam_status[u]),
                "activity": str(activities[u]),
                "sub_market": str(sub_markets[u]),
            }
            for j, pid in enumerate(product_ids):
                if t_idx <= 4 and j == n_products - 1 and (u % 37 == 0):
                    rec[pid] = np.nan
                else:
                    rec[pid] = float(state[u, j])
            rows.append(rec)

    panel_df = pd.DataFrame(rows)
    return panel_df, products_df, product_ids


@dataclass(frozen=True)
class RuntimeHardwarePolicy:
    als_solver_mode: Literal["reference_cpu", "batched_cpu", "batched_cuda"] = "batched_cpu"
    neighbor_backend: Literal["sklearn_historical", "blocked_revised_cpu", "blocked_revised_cuda"] = "blocked_revised_cpu"
    neighbor_dtype: Literal["float64", "float32"] = "float64"
    gbdt_backend: Literal["hist_gbdt", "xgboost_cpu", "xgboost_gpu", "lightgbm_cpu", "lightgbm_gpu"] = "hist_gbdt"
    gru_backend: Literal["auto", "pytorch", "numpy_reference"] = "auto"
    gru_device: Literal["cpu", "cuda"] = "cpu"
    # M04D-06: Common primary Option C threshold (2 observed snapshots) shared across validation AND outer evaluation
    gru_min_history_months: int = 2
    gru_sensitivity_min_history_months: tuple[int, ...] = ()
    # M04D-05: Explicit primary 3-seed vs exploratory single-seed control for ablations and policies
    ablation_seed_mode: Literal["primary_3_seeds", "exploratory_single_seed"] = "primary_3_seeds"
    policy_seed_mode: Literal["primary_3_seeds", "exploratory_single_seed"] = "primary_3_seeds"
    # M04D-07: Controlled bounded caches
    max_cached_bundles: int = 4
    max_aux_cache_entries: int = 16
    max_positive_pairs: int | None = 50000
    negatives_per_positive: int = 4
    bootstrap_replications: int = 1000
    permutation_replications: int = 10000
    p3_max_users: int | None = 10000
    enforce_scalar_oracle_check: bool = True
    # OPT-A08: Preserve validated M04 protocol by default; explicit opt-in required for proposed timing-free tie-break
    tie_break_policy: Literal["validated_m04_fit_seconds", "deterministic_proposed_v2"] = "validated_m04_fit_seconds"
    # Mission 06-OPT-B operational acceleration & persistence controls (single-GPU A10 deployment only)
    enable_persistent_cache: bool = True
    persistent_cache_dir: str | None = None
    persistent_cache_max_disk_gib: float = 40.0
    neighbor_query_block: int | None = None
    neighbor_ref_block: int | None = None
    neighbor_max_block_memory_bytes: int | None = None
    feature_chunk_size: int | None = None
    parallel_workers: int = 1
    threads_per_worker: int = 12
    cpu_budget: int = 30
    gpu_ids: tuple[int, ...] = ()
    emit_terminal_progress: bool = False

    def __post_init__(self) -> None:
        if self.gru_min_history_months < 1:
            raise ValueError("gru_min_history_months must be >= 1.")
        if self.ablation_seed_mode not in ("primary_3_seeds", "exploratory_single_seed"):
            raise ValueError(f"Unsupported ablation_seed_mode: {self.ablation_seed_mode}")
        if self.policy_seed_mode not in ("primary_3_seeds", "exploratory_single_seed"):
            raise ValueError(f"Unsupported policy_seed_mode: {self.policy_seed_mode}")
        if self.tie_break_policy not in ("validated_m04_fit_seconds", "deterministic_proposed_v2"):
            raise ValueError(f"Unsupported tie_break_policy: {self.tie_break_policy}")
        if self.parallel_workers < 1 or self.threads_per_worker < 1:
            raise ValueError("parallel_workers and threads_per_worker must be >= 1.")
        if len(self.gpu_ids) > 1:
            raise ValueError(
                f"Mission 06-OPT-B supports single-GPU A10 execution only (received gpu_ids={self.gpu_ids}); "
                "multi-GPU training orchestration is not wired in this version (OPT-A05)."
            )

    def scientific_fingerprint(self) -> dict[str, Any]:
        """Return all fields that can influence scientific outputs (hashed into RunConfig)."""
        d = asdict(self)
        for non_sci in (
            "enable_persistent_cache",
            "persistent_cache_dir",
            "persistent_cache_max_disk_gib",
            "emit_terminal_progress",
            "feature_chunk_size",
            "parallel_workers",
            "threads_per_worker",
            "cpu_budget",
            "gpu_ids",
        ):
            d.pop(non_sci, None)
        return d


def compute_search_plan_sha256(search_plan: dict) -> str:
    canonical_payload = {
        k: v for k, v in search_plan.items() if k != "parameter_wiring_verification"
    }
    return sha256_bytes(json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def build_immutable_run_config(
    *,
    run_id: str,
    stage: str,
    mode: str,
    seed: int,
    search_plan: dict,
    runtime: RuntimeHardwarePolicy,
    policy: TransitionPolicy = STRICT_PRIMARY_POLICY,
    families: tuple[str, ...] = ALL_MODEL_FAMILIES,
    run_ablations: bool = True,
    run_policies: bool = True,
    run_statistics: bool = True,
    run_negative_sampling_comparisons: bool = False,
    max_memory_mib: int | None = None,
    min_free_disk_gib: float = 1.0,
    expected_input_hashes: dict[str, str] | None = None,
    allow_scientific_training: bool = False,
    enset_mission_05_receipt_path: str | None = None,
    extra_parameters: dict | None = None,
) -> RunConfig:
    """Build a RunConfig whose immutable SHA-256 covers EVERY input that can alter results (fixes M04D-03)."""
    sp_sha = compute_search_plan_sha256(search_plan)
    fingerprint = {
        "search_plan_sha256": sp_sha,
        "runtime_hardware": runtime.scientific_fingerprint(),
        "transition_policy": asdict(policy),
        "families": list(families),
        "run_ablations": bool(run_ablations),
        "hprr_ablations": list(search_plan.get("hprr_ablations", list(HPRR_ABLATION_SPECS.keys()))),
        "run_policies": bool(run_policies),
        "mc_nba_config": search_plan.get("mc_nba", {}),
        "run_statistics": bool(run_statistics),
        "run_negative_sampling_comparisons": bool(run_negative_sampling_comparisons),
        "seeds": {
            "run_seed": int(seed),
            "cohort_seed": int(search_plan.get("cohort_seed", COHORT_SEED)),
            "tuning_seed": int(search_plan.get("tuning_seed", TUNING_SEED)),
            "fit_seeds": [int(s) for s in search_plan.get("fit_seeds", FIT_SEEDS)],
            "statistics_seed": int(search_plan.get("statistics_seed", STATISTICS_SEED)),
        },
        "temporal": {
            "selection_origin": str(search_plan.get("selection_origin", VALIDATION_ORIGIN)),
            "outer_cutoffs": [str(x) for x in search_plan.get("outer_cutoffs", OUTER_ORIGINS)],
            "outer_horizon_months": int(search_plan.get("outer_horizon_months", HORIZON_MONTHS)),
        },
    }
    return RunConfig(
        run_id=run_id,
        stage=stage,
        mode=mode,
        seed=int(seed),
        max_memory_mib=max_memory_mib,
        min_free_disk_gib=float(min_free_disk_gib),
        expected_input_hashes=dict(expected_input_hashes or {}),
        allow_scientific_training=bool(allow_scientific_training),
        enset_mission_05_receipt_path=enset_mission_05_receipt_path,
        search_plan_sha256=sp_sha,
        pipeline_version=PACKAGE_VERSION,
        pipeline_code_sha256=compute_pipeline_code_sha256(),
        dependency_versions=collect_software_versions(),
        runtime_fingerprint=fingerprint,
        parameters=dict(extra_parameters or {}),
    )


def validate_search_plan_wiring(search_plan: dict) -> dict:
    explicit = search_plan.get("explicit_configurations", {})
    counts: dict[str, int] = {}
    for fam, allowed_keys in ALLOWED_FAMILY_CONFIG_KEYS.items():
        cfgs = explicit.get(fam, [])
        if not cfgs:
            raise ValueError(f"Search plan missing explicit_configurations for family '{fam}'.")
        max_cap = int(search_plan.get("budget", {}).get("max_configs_per_family", 24))
        if len(cfgs) > max_cap:
            raise ValueError(f"Family '{fam}' has {len(cfgs)} configs exceeding budget ceiling {max_cap}.")
        seen_ids: set[str] = set()
        for c in cfgs:
            c_keys = set(c.keys())
            unknown = c_keys - allowed_keys
            missing = allowed_keys - c_keys
            if unknown:
                raise ValueError(f"Unwired/unknown config keys in family '{fam}': {sorted(unknown)}")
            if missing:
                raise ValueError(f"Missing required config keys in family '{fam}': {sorted(missing)}")
            cid = str(c["configuration_id"])
            if cid in seen_ids:
                raise ValueError(f"Duplicate configuration_id '{cid}' in family '{fam}'.")
            seen_ids.add(cid)
            _ = instantiate_model_from_config(fam, c, seed=42, runtime=RuntimeHardwarePolicy())
        counts[fam] = len(cfgs)

    ablations = search_plan.get("hprr_ablations", [])
    for ab_id in ablations:
        _ = build_hprr_ablation_config(str(ab_id))

    return {
        "status": "PASS",
        "search_plan_sha256": compute_search_plan_sha256(search_plan),
        "families_validated": len(counts),
        "config_counts": counts,
        "total_candidate_configs": int(sum(counts.values())),
        "hprr_ablations_validated": len(ablations),
        "dead_parameters_found": 0,
    }


def estimate_config_complexity(family: str, cfg: dict) -> int:
    if family == "global_popularity":
        return 1 if cfg["time_decay_half_life_months"] is None else 2
    if family == "segment_popularity":
        return int(cfg["clusters"]) * (1 if cfg["time_decay_half_life_months"] is None else 2)
    if family == "item_cf":
        return 24 * 24 + (1 if float(cfg["shrinkage"]) > 0 else 0)
    if family == "cluster_item_cf":
        return int(cfg["clusters"]) * 24 * 24
    if family == "implicit_als":
        return int(cfg["factors"]) * int(cfg["iterations"])
    if family == "hprr":
        return int(cfg["neighbors"]) + (10 if cfg["class_weight"] == "balanced" else 0)
    if family == "gradient_boosting":
        return int(cfg["max_iter"]) * int(cfg["max_leaf_nodes"])
    if family == "sequential_gru":
        e = int(cfg["embedding_dim"])
        h = int(cfg["hidden_dim"])
        return 25 * e + 3 * (e * h + h * h + h) + h * 24
    raise ValueError(f"Unknown family: {family}")


def instantiate_model_from_config(
    family: str,
    cfg: dict,
    seed: int,
    runtime: RuntimeHardwarePolicy,
    *,
    is_validation_stage: bool = False,
    gru_min_history_override: int | None = None,
) -> Any:
    """Strictly instantiate a model family from a validated config dictionary (M04-09, M04D-06)."""
    allowed = ALLOWED_FAMILY_CONFIG_KEYS.get(family)
    if allowed is None:
        raise ValueError(f"Unsupported model family: {family}")
    unknown = set(cfg.keys()) - allowed
    missing = allowed - set(cfg.keys())
    if unknown or missing:
        raise ValueError(f"Config key mismatch for '{family}': unknown={sorted(unknown)}, missing={sorted(missing)}")

    if family == "global_popularity":
        return GlobalPopularityModel(
            lookback_months=cfg["lookback_months"],
            time_decay_half_life_months=cfg["time_decay_half_life_months"],
        )
    if family == "segment_popularity":
        return SegmentPopularityModel(
            clusters=int(cfg["clusters"]),
            lookback_months=cfg["lookback_months"],
            time_decay_half_life_months=cfg["time_decay_half_life_months"],
            random_state=int(seed),
        )
    if family == "item_cf":
        return ItemCFModel(
            lookback_months=cfg["lookback_months"],
            shrinkage=float(cfg["shrinkage"]),
            similarity=cfg["similarity"],
        )
    if family == "cluster_item_cf":
        return ClusterItemCFModel(
            clusters=int(cfg["clusters"]),
            min_cluster_users=int(cfg["min_cluster_users"]),
            shrinkage=float(cfg["shrinkage"]),
            lookback_months=cfg["lookback_months"],
            random_state=int(seed),
        )
    if family == "implicit_als":
        return ImplicitALSModel(
            factors=int(cfg["factors"]),
            alpha=float(cfg["alpha"]),
            regularization=float(cfg["regularization"]),
            iterations=int(cfg["iterations"]),
            random_state=int(seed),
            solver_mode=runtime.als_solver_mode,
        )
    if family == "hprr":
        hcfg = HPRRConfig(
            mode="full",
            logistic_C=float(cfg["logistic_C"]),
            class_weight=cfg["class_weight"],
            neighbors=int(cfg["neighbors"]),
            auxiliary_weight=float(cfg["auxiliary_weight"]),
            neighbor_backend=runtime.neighbor_backend,
            neighbor_dtype=runtime.neighbor_dtype,
            als_solver_mode=runtime.als_solver_mode,
            random_state=int(seed),
        )
        return RevisedHPRRModel(hcfg)
    if family == "gradient_boosting":
        impl = str(cfg["implementation"])
        if impl == "sklearn.ensemble.HistGradientBoostingClassifier":
            backend = runtime.gbdt_backend
        elif impl in ("hist_gbdt", "xgboost_cpu", "xgboost_gpu", "lightgbm_cpu", "lightgbm_gpu"):
            backend = impl
        else:
            raise ValueError(f"Unsupported gradient_boosting implementation: {impl}")
        return GradientBoostingRanker(
            backend=backend,
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        )
    if family == "sequential_gru":
        # M04D-06: Identical primary min_history_months across validation AND outer evaluation
        min_hist = int(gru_min_history_override) if gru_min_history_override is not None else int(runtime.gru_min_history_months)
        return SequentialGRURanker(
            embedding_dim=int(cfg["embedding_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            learning_rate=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
            max_epochs=int(cfg["max_epochs"]),
            batch_size=int(cfg["batch_size"]),
            min_history_months=min_hist,
            max_history_months=6,
            random_state=int(seed),
            backend=runtime.gru_backend,
            device=runtime.gru_device,
        )
    raise AssertionError("Unreachable")


def select_best_configuration(
    candidates: list[dict],
    tie_tol: float = 1e-6,
    *,
    tie_break_policy: Literal["validated_m04_fit_seconds", "deterministic_proposed_v2"] = "validated_m04_fit_seconds",
) -> dict:
    """Select best validation configuration within tie_tol.

    OPT-A08 note:
    - Default `validated_m04_fit_seconds` preserves the approved Mission 04/05 protocol
      `(parameter_complexity, fit_seconds, configuration_id)` without silent alteration.
      Because `fit_seconds` depends on cache warmth, thread concurrency, and hardware load,
      the returned record flags `tie_break_timing_sensitive` whenever >= 2 near-best
      candidates share the minimum `parameter_complexity`.
    - Proposed amendment `deterministic_proposed_v2` removes `fit_seconds` and sorts
      strictly by `(parameter_complexity, configuration_id)` once approved explicitly by
      the scientific lead.
    """
    if tie_break_policy not in ("validated_m04_fit_seconds", "deterministic_proposed_v2"):
        raise ValueError(f"Unsupported tie_break_policy: {tie_break_policy}")
    trainable = [c for c in candidates if c.get("status") == "TRAINED" and np.isfinite(c.get("validation_ndcg@5", np.nan))]
    if not trainable:
        return {
            "status": STATUS_NOT_TRAINABLE,
            "winner": None,
            "reason": "All candidate configurations were NOT_TRAINABLE.",
            "tie_break_policy": tie_break_policy,
        }
    best_ndcg = max(float(c["validation_ndcg@5"]) for c in trainable)
    near_best = [c for c in trainable if (best_ndcg - float(c["validation_ndcg@5"])) <= float(tie_tol)]

    min_complexity = min(int(c["parameter_complexity"]) for c in near_best)
    min_complexity_ties = [c for c in near_best if int(c["parameter_complexity"]) == min_complexity]
    timing_sensitive = len(min_complexity_ties) > 1
    proposed_det_sorted = sorted(
        near_best,
        key=lambda c: (int(c["parameter_complexity"]), str(c["configuration_id"])),
    )
    proposed_det_winner_id = str(proposed_det_sorted[0]["configuration_id"])

    if tie_break_policy == "deterministic_proposed_v2":
        ordered = proposed_det_sorted
    else:
        ordered = sorted(
            near_best,
            key=lambda c: (
                int(c["parameter_complexity"]),
                float(c["fit_seconds"]),
                str(c["configuration_id"]),
            ),
        )
    winner = ordered[0]
    return {
        "status": "SELECTED",
        "winner": winner,
        "best_ndcg@5": best_ndcg,
        "tied_within_tol_count": len(near_best),
        "tie_tol": float(tie_tol),
        "tie_break_policy": tie_break_policy,
        "tie_break_timing_sensitive": bool(timing_sensitive),
        "deterministic_proposed_winner_id": proposed_det_winner_id,
    }


def scores_to_top5(scores: np.ndarray, eligible_mask: np.ndarray, top_n: int = 5) -> np.ndarray:
    n_users, _ = scores.shape
    recs = np.full((n_users, top_n), -1, dtype=np.int64)
    for u in range(n_users):
        elig = np.asarray(eligible_mask[u], dtype=bool) & np.isfinite(scores[u])
        cands = np.flatnonzero(elig)
        if len(cands) == 0:
            continue
        ranked = cands[np.lexsort((cands, -scores[u, cands]))]
        k = min(top_n, len(ranked))
        recs[u, :k] = ranked[:k]
    return recs


def mature_training_origins_for_cutoff(
    panel_dates: list[int],
    fit_cutoff: int,
    horizon_months: int = HORIZON_MONTHS,
    min_prior_months: int = 1,
) -> list[int]:
    sorted_dates = sorted(int(d) for d in panel_dates)
    if not sorted_dates:
        return []
    first_date = sorted_dates[0]
    mature = []
    for d in sorted_dates:
        if month_diff(first_date, d) < int(min_prior_months):
            continue
        h_end = add_months_yyyymmdd(d, int(horizon_months))
        if d < int(fit_cutoff) and h_end <= int(fit_cutoff):
            mature.append(d)
    return mature


# Standardized negative sampling comparison registry (M04D-08)
NEGATIVE_SAMPLING_COMPARISON_SPECS: tuple[dict, ...] = (
    {
        "variant_id": "corrected_primary_ratio4_noreplace",
        "protocol_track": "corrected_temporal_primary",
        "mode": "corrected_temporal",
        "negatives_per_positive": 4,
        "replace": False,
        "include_non_adopter_negatives": False,
        "non_adopter_negative_ratio": 0.0,
        "strict_corrected_mode": True,
    },
    {
        "variant_id": "corrected_ratio1",
        "protocol_track": "corrected_temporal_sensitivity",
        "mode": "corrected_temporal",
        "negatives_per_positive": 1,
        "replace": False,
        "include_non_adopter_negatives": False,
        "non_adopter_negative_ratio": 0.0,
        "strict_corrected_mode": True,
    },
    {
        "variant_id": "corrected_ratio2",
        "protocol_track": "corrected_temporal_sensitivity",
        "mode": "corrected_temporal",
        "negatives_per_positive": 2,
        "replace": False,
        "include_non_adopter_negatives": False,
        "non_adopter_negative_ratio": 0.0,
        "strict_corrected_mode": True,
    },
    {
        "variant_id": "corrected_ratio8",
        "protocol_track": "corrected_temporal_sensitivity",
        "mode": "corrected_temporal",
        "negatives_per_positive": 8,
        "replace": False,
        "include_non_adopter_negatives": False,
        "non_adopter_negative_ratio": 0.0,
        "strict_corrected_mode": True,
    },
    {
        "variant_id": "corrected_with_replacement",
        "protocol_track": "corrected_temporal_sensitivity",
        "mode": "corrected_temporal",
        "negatives_per_positive": 4,
        "replace": True,
        "include_non_adopter_negatives": False,
        "non_adopter_negative_ratio": 0.0,
        "strict_corrected_mode": True,
    },
    {
        "variant_id": "corrected_population_aligned_non_adopters",
        "protocol_track": "corrected_temporal_sensitivity",
        "mode": "corrected_temporal",
        "negatives_per_positive": 4,
        "replace": False,
        "include_non_adopter_negatives": True,
        "non_adopter_negative_ratio": 2.0,
        "strict_corrected_mode": True,
    },
    {
        "variant_id": "historical_repro_unmasked_comparison",
        "protocol_track": "historical_reproduction_quarantined",
        "mode": "historical_repro",
        "negatives_per_positive": 4,
        "replace": False,
        "include_non_adopter_negatives": False,
        "non_adopter_negative_ratio": 0.0,
        "strict_corrected_mode": False,
    },
)


class ScientificPipelineRunner:
    """Optimized config-driven end-to-end runner with persistent cache, fine checkpoints, parallel execution, and telemetry."""

    def __init__(
        self,
        run_dir: Path,
        run_config: RunConfig,
        search_plan: dict,
        panel_df: pd.DataFrame,
        products_df: pd.DataFrame,
        product_ids: tuple[str, ...],
        runtime: RuntimeHardwarePolicy = RuntimeHardwarePolicy(),
        policy: TransitionPolicy = STRICT_PRIMARY_POLICY,
        families: tuple[str, ...] = ALL_MODEL_FAMILIES,
        run_ablations: bool = True,
        run_policies: bool = True,
        run_statistics: bool = True,
        run_negative_sampling_comparisons: bool = False,
        interrupt_after_steps: int | None = None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.run_config = run_config
        self.search_plan = search_plan
        self.panel_df = panel_df
        self.products_df = align_products_to_catalog(products_df, product_ids)
        self.product_ids = tuple(product_ids)
        self.category_codes = pd.Categorical(self.products_df["category"].astype(str)).codes.astype(np.int32)
        self.runtime = runtime
        self.policy = policy
        self.families = tuple(families)
        self.run_ablations = bool(run_ablations)
        self.run_policies = bool(run_policies)
        self.run_statistics = bool(run_statistics)
        self.run_negative_sampling_comparisons = bool(run_negative_sampling_comparisons)
        self.interrupt_after_steps = interrupt_after_steps
        self._executed_this_invocation = 0
        self._working_dir = self.run_dir / ".working_arrays"
        self._cache_lock = threading.Lock()
        self._panel_digest = self._compute_panel_digest()

        cache_dir = (
            Path(runtime.persistent_cache_dir).resolve()
            if runtime.persistent_cache_dir
            else (self.run_dir / ".private_scientific_cache")
        )
        self._persistent_cache = PersistentScientificCache(
            cache_dir,
            max_disk_gib=runtime.persistent_cache_max_disk_gib,
            enabled=runtime.enable_persistent_cache,
            code_signature=run_config.pipeline_code_sha256,
        )
        self._telemetry = ProgressTelemetryTracker(
            self.run_dir / "progress_telemetry.jsonl",
            emit_terminal=runtime.emit_terminal_progress,
        )
        hprr_cfgs = search_plan.get("explicit_configurations", {}).get("hprr", [])
        prefetch_k = max([int(c.get("neighbors", 50)) for c in hprr_cfgs] + [50])
        self._aux_cache = AuxiliaryModelCache(
            max_entries=runtime.max_aux_cache_entries,
            persistent_cache=self._persistent_cache,
            telemetry=self._telemetry,
            prefetch_max_neighbors=prefetch_k,
            neighbor_query_block=runtime.neighbor_query_block,
            neighbor_ref_block=runtime.neighbor_ref_block,
            neighbor_max_block_memory_bytes=runtime.neighbor_max_block_memory_bytes,
        )
        # M04D-07: Bounded LRU bundle cache in RAM backed by PersistentScientificCache on disk
        self._bundle_cache: OrderedDict[int, AsOfBundle] = OrderedDict()
        self._bundle_cache_evictions: int = 0
        self._outcome_cache: OrderedDict[int, HorizonOutcomes] = OrderedDict()
        self._cohort_cache: dict[int, P3CohortDefinition] = {}
        self._sup_pairs_cache: OrderedDict[str, tuple[pd.DataFrame, dict]] = OrderedDict()

    def _compute_panel_digest(self) -> str:
        if self.run_config.expected_input_hashes:
            return sha256_bytes(
                json.dumps(
                    {
                        "expected_input_hashes": self.run_config.expected_input_hashes,
                        "product_ids": list(self.product_ids),
                        "n_rows": int(len(self.panel_df)),
                        "n_cols": int(self.panel_df.shape[1]),
                        "pipeline_code_sha256": str(self.run_config.pipeline_code_sha256),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            )
        # OPT-A01 fix: full-content exact DataFrame digest (no reliance on sums, NaN counts, or head-64 IDs!)
        return sha256_bytes(
            json.dumps(
                {
                    "panel_exact_sha256": sha256_dataframe_exact(self.panel_df),
                    "product_ids": list(self.product_ids),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        )

    def _get_bundle(self, origin: int) -> AsOfBundle:
        o = int(origin)
        with self._cache_lock:
            if o in self._bundle_cache:
                self._bundle_cache.move_to_end(o)
                return self._bundle_cache[o]

        disk_key = self._persistent_cache.make_key(
            "bundles",
            {
                "panel_digest": self._panel_digest,
                "origin_date": o,
                "product_ids": list(self.product_ids),
                "policy": asdict(self.policy),
                "code_version": PACKAGE_VERSION,
            },
        )
        hit, loaded = self._persistent_cache.get_pickle("bundles", disk_key)
        if hit and loaded is not None:
            b = loaded
        else:
            t0 = time.perf_counter()
            b = build_as_of_bundle(self.panel_df, o, self.product_ids, policy=self.policy)
            b.provenance["source_data_digest"] = self._panel_digest
            b._content_fingerprints_cache = None
            _ = b.content_fingerprints()  # Memoize once before disk persistence!
            self._persistent_cache.put_pickle(
                "bundles",
                disk_key,
                b,
                provenance={"origin_date": o, "n_users": len(b.customer_ids)},
            )
            self._telemetry.emit(
                substep="build_as_of_bundle",
                origin_date=o,
                elapsed_seconds=time.perf_counter() - t0,
                cache_hits=self._persistent_cache.hits,
                cache_misses=self._persistent_cache.misses,
            )

        with self._cache_lock:
            self._bundle_cache[o] = b
            self._bundle_cache.move_to_end(o)
            while len(self._bundle_cache) > max(1, int(self.runtime.max_cached_bundles)):
                self._bundle_cache.popitem(last=False)
                self._bundle_cache_evictions += 1
        return b

    def release_caches(self) -> None:
        with self._cache_lock:
            self._bundle_cache.clear()
            self._outcome_cache.clear()
            self._sup_pairs_cache.clear()
            self._aux_cache.clear()
        gc.collect()

    def _get_outcomes(self, origin: int, horizon_months: int) -> HorizonOutcomes:
        o = int(origin)
        with self._cache_lock:
            if o in self._outcome_cache:
                self._outcome_cache.move_to_end(o)
                return self._outcome_cache[o]

        b = self._get_bundle(o)
        fps = b.content_fingerprints()
        disk_key = self._persistent_cache.make_key(
            "outcomes",
            {
                "panel_digest": self._panel_digest,
                "origin_date": o,
                "horizon_months": int(horizon_months),
                "bundle_content_sha256": fps["bundle_content_sha256"],
                "product_ids": list(self.product_ids),
                "policy": asdict(self.policy),
                "code_version": PACKAGE_VERSION,
            },
        )
        hit, loaded = self._persistent_cache.get_pickle("outcomes", disk_key)
        if hit and loaded is not None:
            out = loaded
        else:
            t0 = time.perf_counter()
            out = extract_horizon_outcomes(self.panel_df, b, horizon_months=horizon_months, policy=self.policy)
            self._persistent_cache.put_pickle(
                "outcomes",
                disk_key,
                out,
                provenance={"origin_date": o, "horizon_months": int(horizon_months)},
            )
            self._telemetry.emit(
                substep="extract_horizon_outcomes",
                origin_date=o,
                elapsed_seconds=time.perf_counter() - t0,
                cache_hits=self._persistent_cache.hits,
                cache_misses=self._persistent_cache.misses,
            )

        with self._cache_lock:
            self._outcome_cache[o] = out
            self._outcome_cache.move_to_end(o)
            while len(self._outcome_cache) > max(2, int(self.runtime.max_cached_bundles) * 2):
                self._outcome_cache.popitem(last=False)
        return out

    def _get_cohort(self, origin: int, cohort_seed: int) -> P3CohortDefinition:
        o = int(origin)
        with self._cache_lock:
            if o in self._cohort_cache:
                return self._cohort_cache[o]
        b = self._get_bundle(o)
        coh = build_p3_cohort(
            b,
            max_users=self.runtime.p3_max_users,
            cohort_seed=cohort_seed,
            require_exact_snapshot=True,
            require_all_24_known=True,
        )
        with self._cache_lock:
            self._cohort_cache[o] = coh
        return coh

    def _get_supervised_pairs(
        self,
        eval_origin: int,
        mature_origins: list[int],
        horizon_months: int,
        ns_cfg: NegativeSamplingConfig,
    ) -> tuple[pd.DataFrame, dict, dict[int, AsOfBundle]]:
        origin_pairs = [(self._get_bundle(o), self._get_outcomes(o, horizon_months)) for o in mature_origins]
        sup_bundles = {o: b for (b, _), o in zip(origin_pairs, mature_origins)}
        skey = self._persistent_cache.make_key(
            "supervised_pairs",
            {
                "panel_digest": self._panel_digest,
                "eval_origin": int(eval_origin),
                "mature_origins": [int(o) for o in mature_origins],
                "horizon_months": int(horizon_months),
                "ns_cfg": asdict(ns_cfg),
                "policy": asdict(self.policy),
            },
        )
        with self._cache_lock:
            if skey in self._sup_pairs_cache:
                self._sup_pairs_cache.move_to_end(skey)
                sup_pairs, sup_diag = self._sup_pairs_cache[skey]
                return sup_pairs, sup_diag, sup_bundles

        hit, loaded = self._persistent_cache.get_pickle("supervised_pairs", skey)
        if hit and loaded is not None:
            sup_pairs, sup_diag = loaded
        else:
            t0 = time.perf_counter()
            sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(
                origin_pairs, ns_cfg, fit_cutoff_date=eval_origin
            )
            self._persistent_cache.put_pickle(
                "supervised_pairs",
                skey,
                (sup_pairs, sup_diag),
                provenance={"eval_origin": int(eval_origin), "n_rows": int(len(sup_pairs))},
            )
            self._telemetry.emit(
                substep="sample_multi_origin_supervised_pairs",
                origin_date=eval_origin,
                seed=ns_cfg.random_state,
                elapsed_seconds=time.perf_counter() - t0,
                cache_hits=self._persistent_cache.hits,
                cache_misses=self._persistent_cache.misses,
            )

        with self._cache_lock:
            self._sup_pairs_cache[skey] = (sup_pairs, sup_diag)
            while len(self._sup_pairs_cache) > 8:
                self._sup_pairs_cache.popitem(last=False)
        return sup_pairs, sup_diag, sup_bundles

    def _save_working_array(self, key: str, arr: np.ndarray) -> str:
        self._working_dir.mkdir(parents=True, exist_ok=True)
        path = self._working_dir / f"{key}.npy"
        np.save(path, np.asarray(arr, dtype=np.float64))
        return sha256_file(path)

    def _load_working_array(self, key: str, expected_sha256: str) -> np.ndarray:
        path = self._working_dir / f"{key}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing working metric array for resumed checkpoint {key}: {path}")
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise RuntimeError(f"Working metric array checksum mismatch for {key}.")
        return np.load(path)

    def _maybe_interrupt(self) -> None:
        if self.interrupt_after_steps is not None and self._executed_this_invocation >= int(self.interrupt_after_steps):
            raise PipelineInterruptedForResumeTest(
                f"Controlled interruption after executing {self._executed_this_invocation} fresh steps."
            )

    def _fit_and_score_family(
        self,
        family: str,
        cfg: dict,
        seed: int,
        eval_origin: int,
        horizon_months: int,
        panel_dates: list[int],
        *,
        is_validation_stage: bool,
        gru_min_history_override: int | None = None,
    ) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
        eval_bundle = self._get_bundle(eval_origin)
        eval_outcomes = self._get_outcomes(eval_origin, horizon_months)
        cohort_seed = int(self.search_plan.get("cohort_seed", COHORT_SEED))
        cohort = self._get_cohort(eval_origin, cohort_seed)
        c_idx = cohort.selected_user_indices
        elig = eval_bundle.eligible_candidates[c_idx]
        truth = eval_outcomes.corrected_targets[c_idx]
        uncensored = eval_outcomes.uncensored_mask[c_idx]

        model = instantiate_model_from_config(
            family,
            cfg,
            seed=seed,
            runtime=self.runtime,
            is_validation_stage=is_validation_stage,
            gru_min_history_override=gru_min_history_override,
        )
        t0 = time.perf_counter()
        extra_meta: dict[str, Any] = {}
        cid_str = str(cfg["configuration_id"])

        try:
            if family in ("global_popularity", "segment_popularity", "item_cf", "cluster_item_cf", "implicit_als"):
                model.fit(eval_bundle)
                scores = model.score_batch(c_idx)
            elif family in ("hprr", "gradient_boosting"):
                mature_origins = mature_training_origins_for_cutoff(panel_dates, eval_origin, horizon_months)
                if not mature_origins:
                    raise NotTrainableError(f"No mature {horizon_months}-month origins before {eval_origin}.")
                ns_cfg = NegativeSamplingConfig(
                    mode="corrected_temporal",
                    negatives_per_positive=self.runtime.negatives_per_positive,
                    replace=False,
                    distribution="uniform",
                    max_positive_pairs=self.runtime.max_positive_pairs,
                    exclude_censored_horizons=True,
                    require_exact_origin_snapshot=True,
                    weighting="unit",
                    random_state=int(seed),
                )
                sup_pairs, sup_diag, sup_bundles = self._get_supervised_pairs(
                    eval_origin, mature_origins, horizon_months, ns_cfg
                )
                extra_meta["supervised_origins"] = mature_origins
                extra_meta["supervised_rows"] = int(len(sup_pairs))
                extra_meta["supervised_pair_sha256"] = sup_diag["pair_sha256"]

                if family == "hprr":
                    model.fit(
                        eval_bundle,
                        supervised_pairs=sup_pairs,
                        supervised_bundles=sup_bundles,
                        strict_corrected_mode=True,
                        aux_cache=self._aux_cache,
                        feature_chunk_size=self.runtime.feature_chunk_size,
                    )
                else:
                    aux_cfg = HPRRConfig(
                        neighbor_backend=self.runtime.neighbor_backend,
                        neighbor_dtype=self.runtime.neighbor_dtype,
                        als_solver_mode=self.runtime.als_solver_mode,
                        random_state=int(seed),
                    )
                    model.fit(
                        eval_bundle,
                        supervised_pairs=sup_pairs,
                        supervised_bundles=sup_bundles,
                        hprr_aux_config=aux_cfg,
                        aux_cache=self._aux_cache,
                        strict_corrected_mode=True,
                        feature_chunk_size=self.runtime.feature_chunk_size,
                    )
                scores = model.score_batch(c_idx)
            elif family == "sequential_gru":
                mature_origins = mature_training_origins_for_cutoff(panel_dates, eval_origin, horizon_months)
                if not mature_origins:
                    raise NotTrainableError(f"No mature {horizon_months}-month origins before {eval_origin}.")
                train_origins = [(self._get_bundle(o), self._get_outcomes(o, horizon_months)) for o in mature_origins]
                model.fit(eval_bundle, train_origins)
                scores, fallback_mask = model.score_batch(c_idx)
                extra_meta["gru_backend"] = model.resolved_backend_
                extra_meta["gru_min_history_months"] = model.min_history_months
                extra_meta["gru_trained_sequence_users"] = model.n_trained_sequence_users_
                extra_meta["gru_cold_start_fallback_rate"] = float(fallback_mask.mean())
                extra_meta["gru_final_loss"] = float(model.loss_history_[-1]) if model.loss_history_ else None
            else:
                raise ValueError(f"Unknown family: {family}")
        except NotTrainableError as exc:
            return (
                {
                    "status": STATUS_NOT_TRAINABLE,
                    "reason": str(exc),
                    "family": family,
                    "configuration_id": cid_str,
                    "seed": int(seed),
                    "origin_date": int(eval_origin),
                    "fit_seconds": round(time.perf_counter() - t0, 4),
                    "parameter_complexity": estimate_config_complexity(family, cfg),
                },
                None,
                None,
            )

        fit_seconds = round(time.perf_counter() - t0, 4)
        self._telemetry.emit(
            family=family,
            configuration_id=cid_str,
            origin_date=eval_origin,
            seed=seed,
            substep="fit_and_score_complete",
            elapsed_seconds=fit_seconds,
            throughput_per_sec=len(c_idx) / max(fit_seconds, 1e-6),
            cache_hits=self._aux_cache.hits + self._aux_cache.neighbor_store.neighbor_hits + self._aux_cache.feature_frame_hits,
            cache_misses=self._aux_cache.misses + self._aux_cache.neighbor_store.neighbor_misses + self._aux_cache.feature_frame_misses,
        )
        recs = scores_to_top5(scores, elig, top_n=5)
        per_user = evaluate_vectorized(recs, truth, self.category_codes, eligible_candidates=elig)
        if self.runtime.enforce_scalar_oracle_check:
            oracle = evaluate_independent_scalar(recs, truth, self.category_codes, eligible_candidates=elig)
            max_diff = float(np.max(np.abs(per_user - oracle)))
            if max_diff > 1e-12:
                raise AssertionError(f"Vectorized vs scalar oracle mismatch ({max_diff}) for {family}/{cid_str}")
        else:
            max_diff = 0.0

        agg = aggregate_metrics(
            per_user,
            recs,
            catalog_size=len(self.product_ids),
            eligible_candidates=elig,
            uncensored_mask=uncensored,
        )
        result = {
            "status": "TRAINED",
            "family": family,
            "configuration_id": cid_str,
            "seed": int(seed),
            "origin_date": int(eval_origin),
            "fit_seconds": fit_seconds,
            "parameter_complexity": estimate_config_complexity(family, cfg),
            "oracle_max_abs_diff": max_diff,
            "cohort_sha256": cohort.cohort_sha256,
            "metrics": agg,
            **extra_meta,
        }
        return result, per_user, scores

    def run(self) -> dict:
        """Execute full scientific pipeline with exhaustive required_steps, persistent cache, and bounded parallelism."""
        configure_blas_threads(self.runtime.threads_per_worker)
        wiring_report = validate_search_plan_wiring(self.search_plan)
        panel_dates = sorted(int(d) for d in self.panel_df["date_int"].unique().tolist())
        val_origin = parse_date_to_int(self.search_plan.get("selection_origin", VALIDATION_ORIGIN))
        outer_origins = [parse_date_to_int(x) for x in self.search_plan.get("outer_cutoffs", OUTER_ORIGINS)]
        horizon_months = int(self.search_plan.get("outer_horizon_months", HORIZON_MONTHS))
        cohort_seed = int(self.search_plan.get("cohort_seed", COHORT_SEED))
        tuning_seeds = [int(s) for s in self.search_plan.get("budget", {}).get("tuning_seeds_per_config", [42])]
        fit_seeds = [int(s) for s in self.search_plan.get("fit_seeds", FIT_SEEDS)]
        stats_seed = int(self.search_plan.get("statistics_seed", STATISTICS_SEED))

        ablation_seeds = list(fit_seeds) if self.runtime.ablation_seed_mode == "primary_3_seeds" else [fit_seeds[0]]
        policy_seeds = list(fit_seeds) if self.runtime.policy_seed_mode == "primary_3_seeds" else [fit_seeds[0]]

        required_steps_list: list[str] = []
        not_trainable_families: list[str] = []
        not_trainable_outer_entries: list[str] = []
        req_lock = threading.Lock()

        par_plan = ParallelExecutionPlan(
            workers=int(self.runtime.parallel_workers),
            threads_per_worker=int(self.runtime.threads_per_worker),
            cpu_budget=max(int(self.runtime.cpu_budget), int(self.runtime.parallel_workers) * int(self.runtime.threads_per_worker)),
            gpu_ids=tuple(self.runtime.gpu_ids),
            executor_kind="thread" if (int(self.runtime.parallel_workers) > 1 and self.interrupt_after_steps is None) else "sequential",
        )

        with ExperimentOrchestrator(self.run_dir, self.run_config) as orch:
            orch.initialize_or_resume()

            def _run_checkpointed(
                step_name: str,
                fn,
                *,
                origin: int | str | None = None,
                family: str | None = None,
                config_id: str | None = None,
                seed: int | None = None,
                mandatory: bool = True,
            ) -> dict:
                key = orch.checkpoint_key(step_name, origin=origin, family=family, config_id=config_id, seed=seed)
                if mandatory:
                    with req_lock:
                        required_steps_list.append(key)
                with orch._state_lock:
                    state = json.loads(orch.state_path.read_text())
                    already_done = key in state["completed_steps"] and (orch.checkpoints_dir / f"{key}.json").is_file()
                if not already_done:
                    self._maybe_interrupt()
                rec = orch.run_step(step_name, fn, origin=origin, family=family, config_id=config_id, seed=seed)
                if not already_done:
                    with req_lock:
                        self._executed_this_invocation += 1
                return rec["result"]

            # 1. Pre-flight & cohort/censoring diagnostics
            cohort_diagnostics = _run_checkpointed(
                "cohort_and_censoring_diagnostics",
                lambda: {
                    "wiring": wiring_report,
                    "validation_origin": {
                        "cohort": self._get_cohort(val_origin, cohort_seed).summary(),
                        "followup_slices": describe_p3_followup_slices(
                            self._get_cohort(val_origin, cohort_seed),
                            self._get_bundle(val_origin),
                            self._get_outcomes(val_origin, horizon_months),
                        ),
                    },
                    "outer_origins": {
                        str(o): {
                            "cohort": self._get_cohort(o, cohort_seed).summary(),
                            "followup_slices": describe_p3_followup_slices(
                                self._get_cohort(o, cohort_seed),
                                self._get_bundle(o),
                                self._get_outcomes(o, horizon_months),
                            ),
                        }
                        for o in outer_origins
                    },
                },
            )

            # 2. Validation-only hyperparameter selection (consistent GRU Option C min_history_months)
            selected_winners: dict[str, dict] = {}
            explicit_cfgs = self.search_plan["explicit_configurations"]

            for fam in self.families:
                cfgs_for_fam = explicit_cfgs[fam]

                def _eval_one_cfg(cfg_item: dict, _fam: str = fam) -> dict:
                    cid = str(cfg_item["configuration_id"])
                    seed_res = []
                    for s in tuning_seeds:
                        res_s = _run_checkpointed(
                            "validation_tune",
                            lambda _f=_fam, _c=cfg_item, _s=s: self._fit_and_score_family(
                                _f, _c, _s, val_origin, horizon_months, panel_dates, is_validation_stage=True
                            )[0],
                            origin=val_origin,
                            family=_fam,
                            config_id=cid,
                            seed=s,
                        )
                        seed_res.append(res_s)
                    if all(r["status"] == "TRAINED" for r in seed_res):
                        val_ndcg = float(np.mean([r["metrics"]["ndcg@5"] for r in seed_res]))
                        return {
                            "status": "TRAINED",
                            "configuration_id": cid,
                            "config": cfg_item,
                            "validation_ndcg@5": val_ndcg,
                            "fit_seconds": float(np.mean([r["fit_seconds"] for r in seed_res])),
                            "parameter_complexity": int(seed_res[0]["parameter_complexity"]),
                        }
                    return {
                        "status": STATUS_NOT_TRAINABLE,
                        "configuration_id": cid,
                        "config": cfg_item,
                        "reason": seed_res[0].get("reason", STATUS_NOT_TRAINABLE),
                        "validation_ndcg@5": None,
                        "fit_seconds": float(np.mean([r["fit_seconds"] for r in seed_res])),
                        "parameter_complexity": int(seed_res[0]["parameter_complexity"]),
                    }

                can_parallel_fam = (
                    par_plan.workers > 1
                    and par_plan.executor_kind == "thread"
                    and len(cfgs_for_fam) > 1
                    and fam not in ("sequential_gru",)
                )
                if can_parallel_fam:
                    # Warm first config sequentially to populate shared auxiliary/neighbor/feature caches cleanly
                    first_res = _eval_one_cfg(cfgs_for_fam[0])
                    rest_tasks = [
                        (str(c["configuration_id"]), lambda _c=c: _eval_one_cfg(_c))
                        for c in cfgs_for_fam[1:]
                    ]
                    rest_out = [res for _, res in run_parallel_tasks(rest_tasks, plan=par_plan)]
                    cand_results = [first_res, *rest_out]
                else:
                    cand_results = [_eval_one_cfg(c) for c in cfgs_for_fam]

                sel = _run_checkpointed(
                    "validation_select_winner",
                    lambda _cands=cand_results: select_best_configuration(
                        _cands,
                        tie_tol=1e-6,
                        tie_break_policy=self.runtime.tie_break_policy,
                    ),
                    origin=val_origin,
                    family=fam,
                )
                selected_winners[fam] = sel
                if sel["status"] != "SELECTED":
                    not_trainable_families.append(fam)

            # 3. Outer evaluation across frozen winners & fit_seeds
            outer_results: dict[str, dict[str, dict]] = {str(o): {} for o in outer_origins}
            outer_customer_ndcg: dict[int, dict[str, tuple[np.ndarray, tuple[str, ...]]]] = {o: {} for o in outer_origins}
            # Store per-seed HPRR score matrices for multi-seed policies (M04D-05)
            hprr_scores_by_origin_seed: dict[int, dict[int, np.ndarray]] = {o: {} for o in outer_origins}
            gru_sensitivity_results: dict[str, dict[str, dict]] = {}

            for orig in outer_origins:
                cohort_o = self._get_cohort(orig, cohort_seed)
                for fam in self.families:
                    sel = selected_winners[fam]
                    if sel["status"] != "SELECTED":
                        outer_results[str(orig)][fam] = {"status": STATUS_NOT_TRAINABLE, "reason": sel.get("reason")}
                        not_trainable_outer_entries.append(f"{orig}:{fam}")
                        continue
                    w_cfg = sel["winner"]["config"]
                    w_cid = str(w_cfg["configuration_id"])

                    per_seed_records = []
                    per_seed_ndcg_vecs = []
                    per_seed_cids = []
                    for s in fit_seeds:
                        step_key = orch.checkpoint_key("outer_eval", origin=orig, family=fam, config_id=w_cid, seed=s)

                        def _do_outer(_f=fam, _c=w_cfg, _s=s, _o=orig, _k=step_key):
                            res_d, pu_mat, scores_mat = self._fit_and_score_family(
                                _f, _c, _s, _o, horizon_months, panel_dates, is_validation_stage=False
                            )
                            if res_d["status"] == "TRAINED" and pu_mat is not None:
                                res_d["per_user_metrics_sha256"] = self._save_working_array(_k, pu_mat)
                                if _f == "hprr" and _s in policy_seeds and scores_mat is not None:
                                    res_d["hprr_scores_sha256"] = self._save_working_array(f"{_k}__scores", scores_mat)
                            return res_d

                        rec_s = _run_checkpointed("outer_eval", _do_outer, origin=orig, family=fam, config_id=w_cid, seed=s)
                        per_seed_records.append(rec_s)
                        if rec_s["status"] == "TRAINED":
                            pu = self._load_working_array(step_key, rec_s["per_user_metrics_sha256"])
                            ndcg_col = RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")
                            per_seed_ndcg_vecs.append(pu[:, ndcg_col])
                            per_seed_cids.append(cohort_o.selected_customer_ids)
                            if fam == "hprr" and s in policy_seeds and "hprr_scores_sha256" in rec_s:
                                hprr_scores_by_origin_seed[orig][s] = self._load_working_array(
                                    f"{step_key}__scores", rec_s["hprr_scores_sha256"]
                                )

                    if len(per_seed_ndcg_vecs) == len(fit_seeds):
                        avg_vec, seed_summary = average_across_seeds(per_seed_ndcg_vecs, per_seed_cids)
                        outer_customer_ndcg[orig][fam] = (avg_vec, cohort_o.selected_customer_ids)
                        mean_metrics = {
                            m_name: float(np.mean([r["metrics"][m_name] for r in per_seed_records]))
                            for m_name in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length")
                        }
                        outer_results[str(orig)][fam] = {
                            "status": "TRAINED",
                            "configuration_id": w_cid,
                            "seed_summary_ndcg@5": seed_summary,
                            "mean_metrics_across_seeds": mean_metrics,
                            "per_seed": per_seed_records,
                        }
                    else:
                        outer_results[str(orig)][fam] = {
                            "status": STATUS_NOT_TRAINABLE,
                            "configuration_id": w_cid,
                            "per_seed": per_seed_records,
                        }
                        not_trainable_outer_entries.append(f"{orig}:{fam}")

                # M04D-06: Optional separate GRU sensitivity thresholds (using validation-frozen winner; NEVER tuning on outer!)
                if (
                    self.runtime.gru_sensitivity_min_history_months
                    and "sequential_gru" in selected_winners
                    and selected_winners["sequential_gru"]["status"] == "SELECTED"
                ):
                    w_gru = selected_winners["sequential_gru"]["winner"]["config"]
                    gru_sensitivity_results[str(orig)] = {}
                    for sens_h in self.runtime.gru_sensitivity_min_history_months:
                        s_records = []
                        for s in fit_seeds:
                            rec_sens = _run_checkpointed(
                                "gru_history_sensitivity",
                                lambda _c=w_gru, _s=s, _o=orig, _mh=int(sens_h): self._fit_and_score_family(
                                    "sequential_gru",
                                    _c,
                                    _s,
                                    _o,
                                    horizon_months,
                                    panel_dates,
                                    is_validation_stage=False,
                                    gru_min_history_override=_mh,
                                )[0],
                                origin=orig,
                                family="sequential_gru",
                                config_id=f"sens_min_hist_{int(sens_h)}",
                                seed=s,
                            )
                            s_records.append(rec_sens)
                        gru_sensitivity_results[str(orig)][f"min_history_months_{int(sens_h)}"] = {
                            "analysis_type": "sensitivity_frozen_winner_no_outer_retuning",
                            "min_history_months": int(sens_h),
                            "per_seed": s_records,
                        }

            # 4. HPRR 16-ablation suite (M04D-05: configurable 3-seed primary vs exploratory single-seed + paired inference)
            ablation_results: dict[str, Any] = {
                "status": STATUS_NOT_EXECUTED,
                "seed_regime": self.runtime.ablation_seed_mode,
                "seeds_used": ablation_seeds,
                "is_repeated_multi_seed": len(ablation_seeds) == len(fit_seeds) and len(ablation_seeds) >= 3,
                "per_origin": {},
                "paired_inference_vs_full_hprr": {},
            }
            if self.runtime.ablation_seed_mode == "exploratory_single_seed":
                ablation_results["disclosure"] = "Exploratory single-seed ablation analysis; must not be reported as 3-seed repeated evaluation."

            if self.run_ablations and "hprr" in selected_winners and selected_winners["hprr"]["status"] == "SELECTED":
                ablation_results["status"] = STATUS_COMPLETED
                w_hprr = selected_winners["hprr"]["winner"]["config"]
                ablation_ids = list(self.search_plan.get("hprr_ablations", list(HPRR_ABLATION_SPECS.keys())))
                ablation_cust_ndcg: dict[int, dict[str, tuple[np.ndarray, tuple[str, ...]]]] = {o: {} for o in outer_origins}

                for orig in outer_origins:
                    ablation_results["per_origin"][str(orig)] = {}
                    eval_bundle = self._get_bundle(orig)
                    eval_outcomes = self._get_outcomes(orig, horizon_months)
                    cohort_o = self._get_cohort(orig, cohort_seed)
                    c_idx = cohort_o.selected_user_indices
                    elig = eval_bundle.eligible_candidates[c_idx]
                    truth = eval_outcomes.corrected_targets[c_idx]
                    uncensored = eval_outcomes.uncensored_mask[c_idx]

                    mature_origins = mature_training_origins_for_cutoff(panel_dates, orig, horizon_months)
                    origin_pairs = [(self._get_bundle(o), self._get_outcomes(o, horizon_months)) for o in mature_origins]
                    sup_bundles = {o: b for (b, _), o in zip(origin_pairs, mature_origins)}

                    for ab_id in ablation_ids:
                        per_seed_ab = []
                        per_seed_vecs = []
                        per_seed_cids = []
                        for s in ablation_seeds:
                            ab_key = orch.checkpoint_key("hprr_ablation", origin=orig, family="hprr", config_id=ab_id, seed=s)

                            def _do_ablation(_ab=ab_id, _o=orig, _s=s, _k=ab_key):
                                base_cfg = HPRRConfig(
                                    mode="full",
                                    logistic_C=float(w_hprr["logistic_C"]),
                                    class_weight=w_hprr["class_weight"],
                                    neighbors=int(w_hprr["neighbors"]),
                                    auxiliary_weight=float(w_hprr["auxiliary_weight"]),
                                    neighbor_backend=self.runtime.neighbor_backend,
                                    neighbor_dtype=self.runtime.neighbor_dtype,
                                    als_solver_mode=self.runtime.als_solver_mode,
                                    random_state=int(_s),
                                )
                                ab_cfg = build_hprr_ablation_config(_ab, base_cfg)
                                ns_cfg = NegativeSamplingConfig(
                                    mode="corrected_temporal",
                                    negatives_per_positive=self.runtime.negatives_per_positive,
                                    replace=False,
                                    distribution="uniform",
                                    max_positive_pairs=self.runtime.max_positive_pairs,
                                    exclude_censored_horizons=True,
                                    require_exact_origin_snapshot=True,
                                    weighting="unit",
                                    random_state=int(_s),
                                )
                                sup_pairs, _, sup_bundles_eff = self._get_supervised_pairs(
                                    _o, mature_origins, horizon_months, ns_cfg
                                )
                                m = RevisedHPRRModel(ab_cfg).fit(
                                    eval_bundle,
                                    supervised_pairs=None if ab_cfg.mode == "auxiliary_only" else sup_pairs,
                                    supervised_bundles=None if ab_cfg.mode == "auxiliary_only" else sup_bundles_eff,
                                    strict_corrected_mode=True,
                                    aux_cache=self._aux_cache,
                                    feature_chunk_size=self.runtime.feature_chunk_size,
                                )
                                sc = m.score_batch(c_idx)
                                recs = scores_to_top5(sc, elig, top_n=5)
                                pu = evaluate_vectorized(recs, truth, self.category_codes, eligible_candidates=elig)
                                agg = aggregate_metrics(
                                    pu, recs, len(self.product_ids), eligible_candidates=elig, uncensored_mask=uncensored
                                )
                                return {
                                    "status": m.training_status_,
                                    "ablation_id": _ab,
                                    "seed": int(_s),
                                    "feature_names": list(m.feature_names_),
                                    "per_user_metrics_sha256": self._save_working_array(_k, pu),
                                    "metrics": agg,
                                }

                            rec_ab = _run_checkpointed(
                                "hprr_ablation",
                                _do_ablation,
                                origin=orig,
                                family="hprr",
                                config_id=ab_id,
                                seed=s,
                            )
                            per_seed_ab.append(rec_ab)
                            pu_ab = self._load_working_array(ab_key, rec_ab["per_user_metrics_sha256"])
                            per_seed_vecs.append(pu_ab[:, RELEVANCE_AND_VARIETY_METRICS.index("ndcg@5")])
                            per_seed_cids.append(cohort_o.selected_customer_ids)

                        avg_ab, seed_sum_ab = average_across_seeds(per_seed_vecs, per_seed_cids)
                        ablation_cust_ndcg[orig][ab_id] = (avg_ab, cohort_o.selected_customer_ids)
                        ablation_results["per_origin"][str(orig)][ab_id] = {
                            "seed_regime": self.runtime.ablation_seed_mode,
                            "seeds_used": ablation_seeds,
                            "is_repeated_multi_seed": ablation_results["is_repeated_multi_seed"],
                            "seed_summary_ndcg@5": seed_sum_ab,
                            "mean_metrics_across_seeds": {
                                m_name: float(np.mean([r["metrics"][m_name] for r in per_seed_ab]))
                                for m_name in (*RELEVANCE_AND_VARIETY_METRICS, "coverage", "mean_list_length")
                            },
                            "per_seed": per_seed_ab,
                        }

                # Customer-clustered multi-origin paired inference of ablations vs full HPRR (accounting for seeds & users)
                if self.run_statistics and all("full" in ablation_cust_ndcg[o] for o in outer_origins):
                    def _do_ablation_stats():
                        pooled_ab: dict[str, dict] = {}
                        raw_p = []
                        names = []
                        for ab_id in ablation_ids:
                            if ab_id == "full":
                                continue
                            orig_deltas = {}
                            for o in outer_origins:
                                f_vec, f_cids = ablation_cust_ndcg[o]["full"]
                                a_vec, a_cids = ablation_cust_ndcg[o][ab_id]
                                if f_cids != a_cids:
                                    raise AssertionError("Customer ID alignment mismatch in ablation inference.")
                                orig_deltas[o] = {cid: float(av - fv) for cid, av, fv in zip(f_cids, a_vec, f_vec)}
                            res = customer_clustered_multi_origin_inference(
                                orig_deltas,
                                seed=stats_seed,
                                bootstrap=self.runtime.bootstrap_replications,
                                permutations=self.runtime.permutation_replications,
                            )
                            pooled_ab[ab_id] = res
                            raw_p.append(res["raw_p"])
                            names.append(ab_id)
                        if raw_p:
                            for nm, ap in zip(names, holm_adjust(raw_p)):
                                pooled_ab[nm]["holm_adjusted_p"] = float(ap)
                        return pooled_ab

                    ablation_results["paired_inference_vs_full_hprr"] = _run_checkpointed(
                        "ablation_statistical_inference", _do_ablation_stats, family="hprr"
                    )

            # 5. Decision & diversification policies (M04D-05: configurable 3-seed primary vs exploratory single-seed)
            policy_results: dict[str, Any] = {
                "status": STATUS_NOT_EXECUTED,
                "seed_regime": self.runtime.policy_seed_mode,
                "seeds_used": policy_seeds,
                "is_repeated_multi_seed": len(policy_seeds) == len(fit_seeds) and len(policy_seeds) >= 3,
                "per_origin": {},
            }
            if self.runtime.policy_seed_mode == "exploratory_single_seed":
                policy_results["disclosure"] = "Exploratory single-seed policy analysis; must not be reported as 3-seed repeated evaluation."

            if self.run_policies and any(hprr_scores_by_origin_seed[o] for o in outer_origins):
                policy_results["status"] = STATUS_COMPLETED
                val_weights = [float(w) for w in self.search_plan.get("mc_nba", {}).get("value_weights", [0.0, 0.1, 0.2, 0.3, 0.4])]
                mmr_lambdas = [float(l) for l in self.search_plan.get("mc_nba", {}).get("mmr_lambdas", [0.0, 0.25, 0.5, 0.75, 1.0])]
                cap = int(self.search_plan.get("mc_nba", {}).get("soft_category_cap", 2))

                for orig in outer_origins:
                    seed_maps = hprr_scores_by_origin_seed[orig]
                    if not seed_maps:
                        continue
                    per_seed_pol: list[dict] = []
                    for s in policy_seeds:
                        if s not in seed_maps:
                            continue
                        scores_mat = seed_maps[s]

                        def _do_policies(_o=orig, _sc=scores_mat, _s=s):
                            b = self._get_bundle(_o)
                            o_out = self._get_outcomes(_o, horizon_months)
                            coh = self._get_cohort(_o, cohort_seed)
                            c_idx = coh.selected_user_indices
                            elig = b.eligible_candidates[c_idx]
                            truth = o_out.corrected_targets[c_idx]
                            uncensored = o_out.uncensored_mask[c_idx]
                            prof_sub = b.profiles.iloc[c_idx].reset_index(drop=True)

                            rows_pol = []
                            for age_flag in (False, True):
                                elig_regime = "ownership_plus_age" if age_flag else "ownership_only"
                                for vw in val_weights:
                                    pout = apply_mc_nba_policy(
                                        _sc,
                                        elig,
                                        self.products_df,
                                        value_weight=vw,
                                        apply_age_rules=age_flag,
                                        profiles_df=prof_sub if age_flag else None,
                                        max_per_category=cap,
                                        top_n=5,
                                        product_ids=self.product_ids,
                                    )
                                    pu = evaluate_vectorized(pout.recommendations, truth, self.category_codes, eligible_candidates=elig)
                                    agg = aggregate_metrics(
                                        pu, pout.recommendations, len(self.product_ids), eligible_candidates=elig, uncensored_mask=uncensored
                                    )
                                    rows_pol.append(
                                        {
                                            "policy": "mc_nba",
                                            "eligibility_regime": elig_regime,
                                            "parameter": vw,
                                            "ndcg@5": agg["ndcg@5"],
                                            "ncv@5": agg["ncv@5"],
                                            "coverage": agg["coverage"],
                                            "mean_list_length": agg["mean_list_length"],
                                            "short_list_count": pout.short_list_count,
                                            "filled_after_cap_count": pout.filled_after_cap_count,
                                        }
                                    )
                                for lam in mmr_lambdas:
                                    pout = apply_mmr_policy(
                                        _sc,
                                        elig,
                                        self.products_df,
                                        mmr_lambda=lam,
                                        apply_age_rules=age_flag,
                                        profiles_df=prof_sub if age_flag else None,
                                        top_n=5,
                                        product_ids=self.product_ids,
                                    )
                                    pu = evaluate_vectorized(pout.recommendations, truth, self.category_codes, eligible_candidates=elig)
                                    agg = aggregate_metrics(
                                        pu, pout.recommendations, len(self.product_ids), eligible_candidates=elig, uncensored_mask=uncensored
                                    )
                                    rows_pol.append(
                                        {
                                            "policy": "mmr",
                                            "eligibility_regime": elig_regime,
                                            "parameter": lam,
                                            "ndcg@5": agg["ndcg@5"],
                                            "ncv@5": agg["ncv@5"],
                                            "coverage": agg["coverage"],
                                            "mean_list_length": agg["mean_list_length"],
                                            "short_list_count": pout.short_list_count,
                                            "filled_after_cap_count": pout.filled_after_cap_count,
                                        }
                                    )
                            return {"origin_date": _o, "seed": int(_s), "policy_rows": rows_pol}

                        per_seed_pol.append(
                            _run_checkpointed("policies_and_pareto", _do_policies, origin=orig, family="hprr", seed=s)
                        )

                    # Aggregate policy points across seeds
                    all_rows_df = pd.concat([pd.DataFrame(r["policy_rows"]) for r in per_seed_pol], ignore_index=True)
                    agg_pol_df = (
                        all_rows_df.groupby(["policy", "eligibility_regime", "parameter"], as_index=False)
                        .agg(
                            {
                                "ndcg@5": "mean",
                                "ncv@5": "mean",
                                "coverage": "mean",
                                "mean_list_length": "mean",
                                "short_list_count": "mean",
                                "filled_after_cap_count": "mean",
                            }
                        )
                    )
                    pareto_own = extract_pareto_frontier(agg_pol_df.loc[agg_pol_df["eligibility_regime"] == "ownership_only"])
                    pareto_age = extract_pareto_frontier(agg_pol_df.loc[agg_pol_df["eligibility_regime"] == "ownership_plus_age"])
                    policy_results["per_origin"][str(orig)] = {
                        "origin_date": orig,
                        "seeds_aggregated": [r["seed"] for r in per_seed_pol],
                        "aggregated_policy_rows": agg_pol_df.to_dict(orient="records"),
                        "pareto_ownership_only_count": int(len(pareto_own)),
                        "pareto_ownership_plus_age_count": int(len(pareto_age)),
                    }

            # 6. Integrated Negative Sampling Comparison Experiments (fixes M04D-08)
            neg_sampling_results: dict[str, Any] = {
                "status": STATUS_NOT_EXECUTED,
                "per_origin": {},
            }
            if (
                self.run_negative_sampling_comparisons
                and "hprr" in selected_winners
                and selected_winners["hprr"]["status"] == "SELECTED"
            ):
                neg_sampling_results["status"] = STATUS_COMPLETED
                w_hprr = selected_winners["hprr"]["winner"]["config"]
                for orig in outer_origins:
                    neg_sampling_results["per_origin"][str(orig)] = {}
                    eval_bundle = self._get_bundle(orig)
                    eval_outcomes = self._get_outcomes(orig, horizon_months)
                    cohort_o = self._get_cohort(orig, cohort_seed)
                    c_idx = cohort_o.selected_user_indices
                    elig = eval_bundle.eligible_candidates[c_idx]
                    truth = eval_outcomes.corrected_targets[c_idx]
                    uncensored = eval_outcomes.uncensored_mask[c_idx]
                    mature_origins = mature_training_origins_for_cutoff(panel_dates, orig, horizon_months)
                    origin_pairs = [(self._get_bundle(o), self._get_outcomes(o, horizon_months)) for o in mature_origins]
                    sup_bundles = {o: b for (b, _), o in zip(origin_pairs, mature_origins)}

                    for spec in NEGATIVE_SAMPLING_COMPARISON_SPECS:
                        vid = spec["variant_id"]
                        per_seed_ns = []
                        for s in ablation_seeds:
                            def _do_ns(_sp=spec, _o=orig, _s=s):
                                hcfg = HPRRConfig(
                                    mode="full",
                                    logistic_C=float(w_hprr["logistic_C"]),
                                    class_weight=w_hprr["class_weight"],
                                    neighbors=int(w_hprr["neighbors"]),
                                    auxiliary_weight=float(w_hprr["auxiliary_weight"]),
                                    neighbor_backend=self.runtime.neighbor_backend,
                                    neighbor_dtype=self.runtime.neighbor_dtype,
                                    als_solver_mode=self.runtime.als_solver_mode,
                                    random_state=int(_s),
                                )
                                if _sp["mode"] == "corrected_temporal":
                                    ns_cfg = NegativeSamplingConfig(
                                        mode="corrected_temporal",
                                        negatives_per_positive=int(_sp["negatives_per_positive"]),
                                        replace=bool(_sp["replace"]),
                                        max_positive_pairs=self.runtime.max_positive_pairs,
                                        exclude_censored_horizons=True,
                                        require_exact_origin_snapshot=True,
                                        include_non_adopter_negatives=bool(_sp["include_non_adopter_negatives"]),
                                        non_adopter_negative_ratio=float(_sp["non_adopter_negative_ratio"]),
                                        random_state=int(_s),
                                    )
                                    pairs_df, diag = sample_multi_origin_corrected_temporal(
                                        origin_pairs, ns_cfg, fit_cutoff_date=_o
                                    )
                                    # M04D-08 hard invariant: ZERO inadmissible negatives in any corrected arm!
                                    for po in diag["per_origin"]:
                                        if (
                                            po["negatives_owned_at_origin"] != 0
                                            or po["negatives_unknown_at_origin"] != 0
                                            or po["negatives_censored"] != 0
                                        ):
                                            raise AssertionError(f"Inadmissible negative entered corrected arm {_sp['variant_id']}!")
                                    m = RevisedHPRRModel(hcfg).fit(
                                        eval_bundle,
                                        supervised_pairs=pairs_df,
                                        supervised_bundles=sup_bundles,
                                        strict_corrected_mode=True,
                                        aux_cache=self._aux_cache,
                                    )
                                    sampling_diag = {
                                        "total_rows": diag["total_rows"],
                                        "total_positives": diag["total_positives"],
                                        "total_negatives": diag["total_negatives"],
                                        "total_non_adopter_negatives": sum(
                                            po["sampled_non_adopter_negatives"] for po in diag["per_origin"]
                                        ),
                                        "inadmissible_negatives_verified_zero": True,
                                    }
                                else:
                                    # Quarantined historical reproduction arm on latest mature origin
                                    from scipy import sparse as sp_mod

                                    b_last, o_last = origin_pairs[-1]
                                    ns_cfg = NegativeSamplingConfig(
                                        mode="historical_repro",
                                        negatives_per_positive=int(_sp["negatives_per_positive"]),
                                        replace=bool(_sp["replace"]),
                                        max_positive_pairs=self.runtime.max_positive_pairs,
                                        exclude_censored_horizons=False,
                                        require_exact_origin_snapshot=False,
                                        random_state=int(_s),
                                    )
                                    cal_csr = sp_mod.csr_matrix(o_last.raw_acquisitions.astype(np.float32))
                                    pairs_df = sample_historical_repro(
                                        b_last.interaction_matrix,
                                        cal_csr,
                                        ns_cfg,
                                        origin_date=b_last.origin_date,
                                        horizon_end_date=int(o_last.horizon_dates[-1]),
                                        customer_ids=b_last.customer_ids,
                                    )
                                    m = RevisedHPRRModel(hcfg).fit(
                                        eval_bundle,
                                        supervised_pairs=pairs_df,
                                        supervised_bundle=b_last,
                                        strict_corrected_mode=False,
                                        aux_cache=self._aux_cache,
                                    )
                                    sampling_diag = {
                                        "total_rows": int(len(pairs_df)),
                                        "total_positives": int((pairs_df["label"] == 1).sum()),
                                        "total_negatives": int((pairs_df["label"] == 0).sum()),
                                        "quarantined_historical_reproduction": True,
                                    }

                                sc = m.score_batch(c_idx)
                                recs = scores_to_top5(sc, elig, top_n=5)
                                pu = evaluate_vectorized(recs, truth, self.category_codes, eligible_candidates=elig)
                                agg = aggregate_metrics(
                                    pu, recs, len(self.product_ids), eligible_candidates=elig, uncensored_mask=uncensored
                                )
                                return {
                                    "status": m.training_status_,
                                    "variant_id": _sp["variant_id"],
                                    "protocol_track": _sp["protocol_track"],
                                    "seed": int(_s),
                                    "sampling_diagnostics": sampling_diag,
                                    "metrics": agg,
                                }

                            per_seed_ns.append(
                                _run_checkpointed(
                                    "negative_sampling_comparison",
                                    _do_ns,
                                    origin=orig,
                                    family="hprr",
                                    config_id=vid,
                                    seed=s,
                                )
                            )
                        neg_sampling_results["per_origin"][str(orig)][vid] = {
                            "protocol_track": spec["protocol_track"],
                            "seeds_used": ablation_seeds,
                            "mean_ndcg@5": float(np.mean([r["metrics"]["ndcg@5"] for r in per_seed_ns])),
                            "per_seed": per_seed_ns,
                        }

            # 7. Paired inference, Holm correction, and customer-clustered multi-origin pooling
            stats_results: dict[str, Any] = {}
            if self.run_statistics and any("hprr" in outer_customer_ndcg[o] for o in outer_origins):
                def _do_stats():
                    comparisons_per_origin: dict[str, dict] = {}
                    pooled_deltas: dict[str, dict[int, dict[str, float]]] = {}
                    baseline_fams = [f for f in self.families if f != "hprr"]

                    for orig in outer_origins:
                        if "hprr" not in outer_customer_ndcg[orig]:
                            continue
                        h_vec, h_cids = outer_customer_ndcg[orig]["hprr"]
                        raw_p_list = []
                        fam_order = []
                        orig_map: dict[str, dict] = {}
                        for bf in baseline_fams:
                            if bf not in outer_customer_ndcg[orig]:
                                continue
                            b_vec, b_cids = outer_customer_ndcg[orig][bf]
                            if b_cids != h_cids:
                                raise AssertionError("Customer ID alignment mismatch in paired inference.")
                            diff = h_vec - b_vec
                            inf = paired_inference(
                                diff,
                                seed=stats_seed,
                                bootstrap=self.runtime.bootstrap_replications,
                                permutations=self.runtime.permutation_replications,
                            )
                            orig_map[bf] = inf
                            raw_p_list.append(inf["raw_p"])
                            fam_order.append(bf)
                            pooled_deltas.setdefault(bf, {})[orig] = {
                                cid: float(dv) for cid, dv in zip(h_cids, diff)
                            }
                        if raw_p_list:
                            adj = holm_adjust(raw_p_list)
                            for bf, ap in zip(fam_order, adj):
                                orig_map[bf]["holm_adjusted_p"] = float(ap)
                        comparisons_per_origin[str(orig)] = orig_map

                    pooled_summary: dict[str, dict] = {}
                    raw_pool_p = []
                    pool_fams = []
                    for bf, orig_dict in pooled_deltas.items():
                        res_p = customer_clustered_multi_origin_inference(
                            orig_dict,
                            seed=stats_seed,
                            bootstrap=self.runtime.bootstrap_replications,
                            permutations=self.runtime.permutation_replications,
                            origin_weighting="equal_origin_weight",
                        )
                        pooled_summary[bf] = res_p
                        raw_pool_p.append(res_p["raw_p"])
                        pool_fams.append(bf)
                    if raw_pool_p:
                        adj_pool = holm_adjust(raw_pool_p)
                        for bf, ap in zip(pool_fams, adj_pool):
                            pooled_summary[bf]["holm_adjusted_p"] = float(ap)

                    return {
                        "reference_model": "hprr",
                        "metric": "ndcg@5",
                        "per_origin_paired_vs_hprr": comparisons_per_origin,
                        "multi_origin_customer_clustered_vs_hprr": pooled_summary,
                    }

                stats_results = _run_checkpointed("statistical_inference", _do_stats)

            # 8. Determine granular scientific_status (M04D-04) — NEVER claim COMPLETED if required results are absent!
            n_total_fams = len(self.families)
            n_untrainable_fams = len(set(not_trainable_families))
            missing_requested_stages: list[str] = []
            if self.run_ablations and ablation_results["status"] != STATUS_COMPLETED:
                missing_requested_stages.append("hprr_ablations")
            if self.run_policies and policy_results["status"] != STATUS_COMPLETED:
                missing_requested_stages.append("policies_and_pareto")
            if self.run_negative_sampling_comparisons and neg_sampling_results["status"] != STATUS_COMPLETED:
                missing_requested_stages.append("negative_sampling_comparisons")
            if self.run_statistics and not stats_results:
                missing_requested_stages.append("statistical_inference")

            if n_untrainable_fams == n_total_fams:
                sci_status = STATUS_NOT_TRAINABLE
            elif missing_requested_stages:
                sci_status = STATUS_SCIENTIFIC_FAILURE
            elif n_untrainable_fams > 0 or not_trainable_outer_entries:
                sci_status = STATUS_PARTIALLY_COMPLETED
            else:
                sci_status = STATUS_COMPLETED

            status_details = {
                "requested_families": list(self.families),
                "not_trainable_families": sorted(set(not_trainable_families)),
                "not_trainable_outer_entries": sorted(set(not_trainable_outer_entries)),
                "missing_requested_stages": missing_requested_stages,
                "gru_primary_min_history_months": int(self.runtime.gru_min_history_months),
                "ablation_seed_mode": self.runtime.ablation_seed_mode,
                "policy_seed_mode": self.runtime.policy_seed_mode,
            }

            summary = {
                "wiring_validation": wiring_report,
                "cohort_and_censoring": cohort_diagnostics,
                "validation_origin": val_origin,
                "outer_origins": outer_origins,
                "horizon_months": horizon_months,
                "validation_winners": {
                    fam: {
                        "status": sel["status"],
                        "winner_configuration_id": sel["winner"]["configuration_id"] if sel.get("winner") else None,
                        "best_ndcg@5": sel.get("best_ndcg@5"),
                    }
                    for fam, sel in selected_winners.items()
                },
                "outer_evaluation": outer_results,
                "gru_history_sensitivity": gru_sensitivity_results,
                "hprr_ablations": ablation_results,
                "policies_and_pareto": policy_results,
                "negative_sampling_comparisons": neg_sampling_results,
                "statistical_inference": stats_results,
                "cache_telemetry": {
                    "aux_cache_hits": self._aux_cache.hits,
                    "aux_cache_misses": self._aux_cache.misses,
                    "aux_cache_evictions": self._aux_cache.evictions,
                    "base_aux_reuses": self._aux_cache.base_aux_reuses,
                    "neighbor_hits": self._aux_cache.neighbor_store.neighbor_hits,
                    "neighbor_misses": self._aux_cache.neighbor_store.neighbor_misses,
                    "neighbor_prefix_reuses": self._aux_cache.neighbor_store.prefix_reuses,
                    "feature_frame_hits": self._aux_cache.feature_frame_hits,
                    "feature_frame_misses": self._aux_cache.feature_frame_misses,
                    "bundle_cache_max_entries": self.runtime.max_cached_bundles,
                    "bundle_cache_evictions": self._bundle_cache_evictions,
                    "persistent_cache": self._persistent_cache.stats(),
                    "progress_events_emitted": self._telemetry.events_emitted,
                },
            }
            export_path = orch.finalize_aggregate_export(
                summary,
                required_steps=tuple(sorted(set(required_steps_list))),
                scientific_status=sci_status,
                status_details=status_details,
            )
            final_export = json.loads(export_path.read_text())
            return {
                "status": final_export["status"],
                "scientific_status": final_export["scientific_status"],
                "technical_status": final_export["technical_status"],
                "export_path": str(export_path),
                "summary": summary,
            }
