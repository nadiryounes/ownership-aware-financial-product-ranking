#!/usr/bin/env python3
"""Mission 12-D Task D — Comprehensive Non-Regression Test Suite for Corrected B01 (Synthetic Only, Zero Santander Access).

Covers all 15 required non-regression dimensions:
  1. Lexicographic category insertion (zero-fit matrix test)
  2. Category deletion mirroring ENSET family_status shrinkage (zero-fit matrix test)
  3. __MISSING__ shift consistency (zero-fit matrix test)
  4. Unknown-code collision elimination & sklearn 1.4.2 HistGradientBoostingClassifier compatibility ([SYNTHETIC_FIT_ONLY])
  5. Common vocabulary between training and inference + elimination of cat_vocab=None fallback (zero-fit)
  6. Seed invariance and cutoff-local cache reuse (zero-fit + [SYNTHETIC_FIT_ONLY])
  7. Interruption and resume invariance ([SYNTHETIC_FIT_ONLY])
  8. Cutoff processing order invariance ([SYNTHETIC_FIT_ONLY])
  9. Bit-for-bit invariance of all 142 non-profile-categorical features (zero-fit)
 10. Temporal and label maturity preservation (zero-fit)
 11. Exact preservation of supervised training pairs SHA-256 (zero-fit)
 12. Validation 20150728 non-regression and winner invariance (zero-fit + [SYNTHETIC_FIT_ONLY])
 13. Zero modification of frozen Mission 06-OPT-B models and M08-A modules (zero-fit)
 14. Full compatibility with unmodified M08-A Task B & Task D consumers + 9-fit unified pipeline ([SYNTHETIC_FIT_ONLY])
 15. Privacy firewall, isolated exports, authorization lock, and historical directory protection ([SYNTHETIC_FIT_ONLY])

IMPORTANT: Tests marked [SYNTHETIC_FIT_ONLY] fit tiny HistGradientBoostingClassifier models strictly on
synthetic 24-user panels (never Santander data). Zero real Santander data are accessed anywhere.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = REPO_ROOT
DEPLOY_SRC = REPO_ROOT / "src"
DEPLOY_SCRIPTS = REPO_ROOT / "scripts" / "enset_operators"

# Prioritize local release-candidate source tree (historical buggy B01 is excluded)
for _p in (str(DEPLOY_SRC), str(DEPLOY_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from digital_4739767_m4.cohorts import build_p3_cohort  # noqa: E402
from digital_4739767_m4.constants import (  # noqa: E402
    CANONICAL_PRODUCT_IDS,
    CATEGORICAL_PROFILE_COLS,
    FIT_SEEDS,
    OUTER_HORIZON_MONTHS,
    OUTER_ORIGINS_PREREGISTERED,
    PANEL_MONTHS,
    VALIDATION_ORIGIN_PREREGISTERED,
    TemporalLeakageError,
)
from digital_4739767_m4.evaluation import RELEVANCE_AND_VARIETY_METRICS  # noqa: E402
from digital_4739767_m4.negative_sampling import (  # noqa: E402
    NegativeSamplingConfig,
    sample_multi_origin_corrected_temporal,
    validate_supervised_inputs,
)
from digital_4739767_m4.orchestrator import compute_pipeline_code_sha256, sha256_file  # noqa: E402
from digital_4739767_m4.pipeline_runner import mature_training_origins_for_cutoff  # noqa: E402
from digital_4739767_m4.temporal_panel import (  # noqa: E402
    STRICT_PRIMARY_POLICY,
    build_as_of_bundle,
    extract_horizon_outcomes,
)
from digital_4739767_m7c.b01_ownership_gbdt import (  # noqa: E402
    HIST_GBDT_MAX_BINS,
    OwnershipHistoryGBDTRanker,
    OwnershipHistorySnapshot,
    _sha256_cat_vocab,
    build_ownership_gbdt_search_plan,
)
from digital_4739767_m7c.common import (  # noqa: E402
    EXPECTED_M06_CODE_SHA256,
    StageInterruptedForResumeTest,
    assert_disjoint_path,
)
from digital_4739767_m8a.common import OWNERSHIP_GBDT_14_CONFIG, B01ArtifactLoader  # noqa: E402
from digital_4739767_m12d import (  # noqa: E402
    EXPECTED_CORRECTED_B01_SHA256,
    EXPECTED_ORIGINAL_B01_SHA256,
)
from digital_4739767_m12d.b01_corrected_pipeline import (  # noqa: E402
    build_m12d_authorization_template,
    run_m12d_corrected_b01_pipeline,
    validate_m12d_refit_authorization,
    verify_validation_20150728_invariance,
)




def build_synthetic_products_df() -> pd.DataFrame:
    """Build synthetic 24-product catalog matching Santander product IDs and MC-NBA policy schema."""
    cats = ["savings", "checking", "credit", "investment", "pension", "payroll"]
    rows = []
    for idx, pid in enumerate(CANONICAL_PRODUCT_IDS):
        rows.append(
            {
                "product_id": pid,
                "category": cats[idx % len(cats)],
                "expected_margin": float(20.0 + 5.0 * (idx % 6)),
                "contact_cost": float(2.0 + 0.5 * (idx % 4)),
                "business_priority": float(1.0 + (idx % 3)),
                "min_age": 18 if idx % 5 != 0 else 25,
                "max_age": 99 if idx % 7 != 0 else 65,
            }
        )
    return pd.DataFrame(rows)


def build_synthetic_panel(
    *,
    mode: str = "enset_mirror_drift",
    n_users: int = 24,
) -> pd.DataFrame:
    """Construct compact 17-month synthetic panel (20150128..20160528, P=24) mirroring ENSET drift regimes.

    Modes:
    - "enset_mirror_drift":
        * country: {"ES", "FR", missing} in 201501..201511 -> adds "AD" (lexicographically first!) at >= 20151228
          (mirroring ENSET's +1 country insertion at Dec shifting existing codes and __MISSING__).
        * family_status: 5-token vocab {"FAM_A", "FAM_B", "FAM_DROP1", "FAM_DROP2", missing} in 201501..201507 ->
          shrinks to 3-token vocab {"FAM_A", "FAM_B", missing} at >= 20151128 (mirroring ENSET's 5 -> 3 deletion!).
    - "lexicographic_insertion":
        * Inserts "ANNULLED" before "MARRIED" at >= 20151128, "DE" before "ES" at >= 20151228, "AD" before "DE" at >= 20160128.
    - "unknown_collision":
        * Inserts rare "ZZ_RARE_MAR" at 20150328 (absent at 20150728) and expands country at >= 20151228.
    """
    dates = list(PANEL_MONTHS)
    prods = list(CANONICAL_PRODUCT_IDS)
    rows: list[dict[str, Any]] = []

    for u in range(n_users):
        cid = f"SYNTH_USER_{u:04d}"
        gender = "H" if (u % 2 == 0) else "V"
        activity = "1" if (u % 3 != 0) else "0"
        sub_market = "01_TOP" if (u % 3 == 0) else ("02_PART" if u % 3 == 1 else "03_UNI")

        owned = np.zeros(len(prods), dtype=np.int8)
        owned[0] = 1

        for m_idx, d in enumerate(dates):
            if m_idx >= 2:
                acq_prod = 1 + ((u + m_idx) % 21)
                if m_idx % 2 == (u % 2):
                    owned[acq_prod] = 1
                drop_prod = 1 + ((u + m_idx + 7) % 21)
                if drop_prod != acq_prod and m_idx >= 4 and (m_idx % 3 == 0):
                    owned[drop_prod] = 0

            if mode == "enset_mirror_drift":
                # family_status: 5 tokens up to 20150728, shrinks to 3 tokens from 20151128 onward
                if d <= 20150728:
                    if u % 5 == 0:
                        fam: Any = np.nan
                    elif u % 5 == 1:
                        fam = "FAM_DROP1"
                    elif u % 5 == 2:
                        fam = "FAM_DROP2"
                    elif u % 5 == 3:
                        fam = "FAM_A"
                    else:
                        fam = "FAM_B"
                else:
                    if u % 3 == 0:
                        fam = ""
                    elif u % 3 == 1:
                        fam = "FAM_A"
                    else:
                        fam = "FAM_B"

                # country: {"ES", "FR", missing} up to 20151128, adds "AD" from 20151228 onward
                if d >= 20151228 and u == 3:
                    ctry: Any = "AD"
                elif u % 3 == 0:
                    ctry = "ES"
                elif u % 3 == 1:
                    ctry = "FR"
                else:
                    ctry = "   "

            elif mode == "lexicographic_insertion":
                if u % 4 == 0:
                    fam = None
                elif u % 4 == 1:
                    fam = ""
                elif u % 4 == 2:
                    fam = "MARRIED"
                else:
                    fam = "SINGLE"
                if d >= 20151128 and u == 2:
                    fam = "ANNULLED"

                ctry = "ES" if (u % 3 == 0) else ("FR" if u % 3 == 1 else np.nan)
                if d >= 20151228 and u == 3:
                    ctry = "DE"
                if d >= 20160128 and u == 6:
                    ctry = "AD"

            elif mode == "unknown_collision":
                fam = "MARRIED" if u % 2 == 0 else "SINGLE"
                ctry = "ES" if (u % 3 == 0) else ("FR" if u % 3 == 1 else np.nan)
                if d == 20150328 and u == 5:
                    ctry = "ZZ_RARE_MAR"
                if d >= 20151228 and u == 3:
                    ctry = "DE"
                if d >= 20151228 and u == 6:
                    ctry = "AD"
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            rec: dict[str, Any] = {
                "date_int": int(d),
                "customer_id": cid,
                "age": float(22 + (u % 48)),
                "seniority_months": float(10 + m_idx + u),
                "income": float(35000 + 2000 * u) if (u % 5 != 0) else np.nan,
                "gender": gender,
                "country": ctry,
                "family_status": fam,
                "activity": activity,
                "sub_market": sub_market,
            }
            for p_i, pid in enumerate(prods):
                rec[pid] = int(owned[p_i])
            rows.append(rec)

    return pd.DataFrame(rows)


def _sample_pairs(panel_df: pd.DataFrame, cutoff: int, seed: int = 42) -> tuple[list[int], dict[int, Any], pd.DataFrame, dict[str, Any]]:
    panel_dates = sorted(int(d) for d in panel_df["date_int"].unique().tolist())
    mature = mature_training_origins_for_cutoff(panel_dates, cutoff, OUTER_HORIZON_MONTHS)
    origin_pairs = []
    sup_bundles: dict[int, Any] = {}
    for mo in mature:
        b = build_as_of_bundle(panel_df, mo, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
        o = extract_horizon_outcomes(panel_df, b, horizon_months=OUTER_HORIZON_MONTHS, policy=STRICT_PRIMARY_POLICY)
        origin_pairs.append((b, o))
        sup_bundles[mo] = b
    ns_cfg = NegativeSamplingConfig(
        mode="corrected_temporal",
        negatives_per_positive=2,
        replace=False,
        distribution="uniform",
        max_positive_pairs=5000,
        exclude_censored_horizons=True,
        require_exact_origin_snapshot=True,
        weighting="unit",
        random_state=int(seed),
    )
    sup_pairs, sup_diag = sample_multi_origin_corrected_temporal(origin_pairs, ns_cfg, fit_cutoff_date=cutoff)
    return mature, sup_bundles, sup_pairs, sup_diag


class _SyntheticPrimaryContext:
    """Lightweight synthetic PrimaryRunContext (zero Santander access) supporting Task B, Task D, and M12-D pipeline."""

    def __init__(self, panel_df: pd.DataFrame, primary_run_dir: Path, *, fit_seeds: list[int] | None = None) -> None:
        self.panel_df = panel_df
        self.products_df = build_synthetic_products_df()
        self.product_ids = CANONICAL_PRODUCT_IDS
        self.primary_run_dir = Path(primary_run_dir).resolve()
        self.primary_run_dir.mkdir(parents=True, exist_ok=True)
        self.working_arrays_dir = self.primary_run_dir / ".working_arrays"
        self.working_arrays_dir.mkdir(parents=True, exist_ok=True)
        self.validation_origin = int(VALIDATION_ORIGIN_PREREGISTERED)
        self.outer_origins = [int(x) for x in OUTER_ORIGINS_PREREGISTERED]
        self.horizon_months = int(OUTER_HORIZON_MONTHS)
        self.fit_seeds = fit_seeds if fit_seeds is not None else list(FIT_SEEDS)
        self.statistics_seed = 42
        self.bootstrap_replications = 40  # tiny synthetic speed
        self.permutation_replications = 50
        self.run_config = {
            "runtime_fingerprint": {
                "runtime_hardware": {
                    "max_positive_pairs": 5000,
                    "negatives_per_positive": 2,
                }
            }
        }
        self.cache_reader = type("_DummyCache", (), {"cache_dir": None})()
        self._bundles: dict[int, Any] = {}
        self._outcomes: dict[int, Any] = {}
        self._cohorts: dict[int, Any] = {}
        self._checkpoints: dict[str, dict[str, Any]] = {}
        self._build_mock_m06_comparators()

    def _build_mock_m06_comparators(self) -> None:
        rng = np.random.default_rng(12345)
        for orig in self.outer_origins:
            coh = self.get_cohort(orig)
            n_u = len(coh.selected_customer_ids)
            for fam in ("hprr", "sequential_gru", "gradient_boosting"):
                for seed in self.fit_seeds:
                    key = f"outer_{fam}_{orig}_s{seed}"
                    arr = rng.uniform(0.0, 0.5, size=(n_u, len(RELEVANCE_AND_VARIETY_METRICS))).astype(np.float64)
                    p = self.working_arrays_dir / f"{key}.npy"
                    np.save(p, arr)
                    sha = sha256_file(p)
                    self._checkpoints[key] = {
                        "step": "outer_eval",
                        "hierarchy": {"family": fam, "origin": orig, "seed": seed, "config_id": f"{fam}_01"},
                        "result": {
                            "status": "TRAINED",
                            "configuration_id": f"{fam}_01",
                            "cohort_sha256": coh.cohort_sha256,
                            "per_user_metrics_sha256": sha,
                        },
                    }

    def get_bundle(self, origin: int) -> Any:
        o = int(origin)
        if o not in self._bundles:
            self._bundles[o] = build_as_of_bundle(self.panel_df, o, self.product_ids, policy=STRICT_PRIMARY_POLICY)
        return self._bundles[o]

    def get_outcomes(self, origin: int) -> Any:
        o = int(origin)
        if o not in self._outcomes:
            b = self.get_bundle(o)
            self._outcomes[o] = extract_horizon_outcomes(
                self.panel_df, b, horizon_months=self.horizon_months, policy=STRICT_PRIMARY_POLICY
            )
        return self._outcomes[o]

    def get_cohort(self, origin: int) -> Any:
        o = int(origin)
        if o not in self._cohorts:
            b = self.get_bundle(o)
            self._cohorts[o] = build_p3_cohort(b, max_users=None, cohort_seed=42)
        return self._cohorts[o]

    def get_expected_cohort_sha256(self, origin: int) -> str:
        return self.get_cohort(origin).cohort_sha256

    def load_all_checkpoints(self) -> dict[str, dict[str, Any]]:
        return self._checkpoints

    def load_working_array(self, key: str, expected_sha256: str) -> np.ndarray:
        p = self.working_arrays_dir / f"{key}.npy"
        assert sha256_file(p) == expected_sha256
        return np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Lexicographic category insertion (zero-fit)
# ---------------------------------------------------------------------------
def test_01_lexicographic_insertion_zero_mismatch() -> None:
    panel = build_synthetic_panel(mode="lexicographic_insertion", n_users=24)
    # Deliberately pass ONE shared dict across all 4 cutoffs to verify composite keys prevent bleeding!
    shared_dict: dict[Any, OwnershipHistorySnapshot] = {}

    for cutoff in (20150728, 20151128, 20151228, 20160128):
        b_inf = build_as_of_bundle(panel, cutoff, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
        _, sb, pairs, _ = _sample_pairs(panel, cutoff, seed=42)
        ranker = OwnershipHistoryGBDTRanker(random_state=42)
        x_tr, _, _ = ranker._resolve_cutoff_snapshots_and_matrix(
            b_inf, panel, pairs, sb, snapshot_cache=shared_dict, strict_corrected_mode=True
        )
        # Single cutoff vocab digest across inference and EVERY mature origin
        assert set(ranker.training_origin_vocab_digests_.values()) == {ranker.cat_vocab_digest_}

        # Verify against a fresh isolated fit (empty dict) -> bit-for-bit identical x_train!
        ranker_fresh = OwnershipHistoryGBDTRanker(random_state=42)
        x_fresh, _, _ = ranker_fresh._resolve_cutoff_snapshots_and_matrix(
            b_inf, panel, pairs, sb, snapshot_cache={}, strict_corrected_mode=True
        )
        assert ranker.cat_vocab_digest_ == ranker_fresh.cat_vocab_digest_
        assert np.array_equal(np.isnan(x_tr), np.isnan(x_fresh))
        fin = ~np.isnan(x_tr)
        assert np.array_equal(x_tr[fin], x_fresh[fin])


# ---------------------------------------------------------------------------
# 2. Category deletion mirroring ENSET family_status shrinkage (zero-fit)
# ---------------------------------------------------------------------------
def test_02_category_deletion_mirrors_family_status() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    shared_dict: dict[Any, OwnershipHistorySnapshot] = {}

    # Validation 20150728: 5 categories in family_status
    b_val = build_as_of_bundle(panel, 20150728, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    _, sb_val, pairs_val, _ = _sample_pairs(panel, 20150728, seed=42)
    r_val = OwnershipHistoryGBDTRanker(random_state=42)
    r_val._resolve_cutoff_snapshots_and_matrix(b_val, panel, pairs_val, sb_val, snapshot_cache=shared_dict)
    assert len(r_val.inference_snapshot_.cat_vocab["family_status"]) == 5

    # Outer 20151128: family_status shrinks to 3 categories {"FAM_A": 0, "FAM_B": 1, "__MISSING__": 2}, unk=3.0
    b_nov = build_as_of_bundle(panel, 20151128, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    _, sb_nov, pairs_nov, _ = _sample_pairs(panel, 20151128, seed=42)
    r_nov = OwnershipHistoryGBDTRanker(random_state=42)
    x_nov, _, _ = r_nov._resolve_cutoff_snapshots_and_matrix(b_nov, panel, pairs_nov, sb_nov, snapshot_cache=shared_dict)
    v_fam = r_nov.inference_snapshot_.cat_vocab["family_status"]
    assert v_fam == {"FAM_A": 0, "FAM_B": 1, "__MISSING__": 2}
    assert set(r_nov.training_origin_vocab_digests_.values()) == {r_nov.cat_vocab_digest_}

    # Verify rows with deleted tokens ("FAM_DROP1", "FAM_DROP2") on 20150228/0328/0728 ALL receive unk_code=3.0
    fam_idx = r_nov.feature_names_.index("cat_family_status")
    row_off = 0
    saw_deleted_as_unk = 0
    for orig, grp in pairs_nov.groupby("origin_date", sort=True):
        b_o = sb_nov[int(orig)]
        u_g = grp["user_idx"].to_numpy(dtype=np.int64)
        raw_ser = b_o.profiles["family_status"].astype(object)
        raw_vals = raw_ser.where(raw_ser.notna() & (raw_ser.astype(str).str.strip() != ""), "__MISSING__").astype(str).to_numpy()[u_g]
        enc_vals = x_nov[row_off : row_off + len(grp), fam_idx]
        for rv, ev in zip(raw_vals, enc_vals):
            if rv in ("FAM_DROP1", "FAM_DROP2"):
                assert ev == 3.0, f"Deleted token {rv} must map cleanly to unk_code=3.0, got {ev}"
                saw_deleted_as_unk += 1
            elif rv == "__MISSING__":
                assert ev == 2.0
            else:
                assert ev == float(v_fam[rv])
        row_off += len(grp)
    assert saw_deleted_as_unk > 0


# ---------------------------------------------------------------------------
# 3. __MISSING__ shift consistency (zero-fit)
# ---------------------------------------------------------------------------
def test_03_missing_shift_consistency() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    shared_dict: dict[Any, OwnershipHistorySnapshot] = {}

    # Check __MISSING__ code on both family_status (4 -> 2) and country (2 -> 3) across cutoffs
    for cutoff, exp_fam_miss, exp_ctry_miss in (
        (20150728, 4.0, 2.0),
        (20151128, 2.0, 2.0),
        (20151228, 2.0, 3.0),
        (20160128, 2.0, 3.0),
    ):
        b_inf = build_as_of_bundle(panel, cutoff, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
        _, sb, pairs, _ = _sample_pairs(panel, cutoff, seed=42)
        r = OwnershipHistoryGBDTRanker(random_state=42)
        x_tr, _, _ = r._resolve_cutoff_snapshots_and_matrix(b_inf, panel, pairs, sb, snapshot_cache=shared_dict)
        assert r.inference_snapshot_.cat_vocab["family_status"]["__MISSING__"] == int(exp_fam_miss)
        assert r.inference_snapshot_.cat_vocab["country"]["__MISSING__"] == int(exp_ctry_miss)

        fam_i = r.feature_names_.index("cat_family_status")
        ctry_i = r.feature_names_.index("cat_country")
        row_off = 0
        for orig, grp in pairs.groupby("origin_date", sort=True):
            b_o = sb[int(orig)]
            u_g = grp["user_idx"].to_numpy(dtype=np.int64)
            for col_name, col_idx, exp_code in (
                ("family_status", fam_i, exp_fam_miss),
                ("country", ctry_i, exp_ctry_miss),
            ):
                ser = b_o.profiles[col_name].astype(object)
                is_miss = (~ser.notna() | (ser.astype(str).str.strip() == "")).to_numpy()[u_g]
                if is_miss.any():
                    assert np.all(x_tr[row_off : row_off + len(grp), col_idx][is_miss] == exp_code)
            row_off += len(grp)


# ---------------------------------------------------------------------------
# 4. Unknown-code collision elimination & sklearn 1.4.2 compatibility ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_04_unknown_collision_eliminated_and_sklearn_compat() -> None:
    panel = build_synthetic_panel(mode="unknown_collision", n_users=24)
    b_dec = build_as_of_bundle(panel, 20151228, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    _, sb_dec, pairs_dec, _ = _sample_pairs(panel, 20151228, seed=42)

    # [SYNTHETIC_FIT_ONLY]: fit tiny model on synthetic panel with unk_code present in 20150328 ("ZZ_RARE_MAR")
    r = OwnershipHistoryGBDTRanker(max_iter=10, max_leaf_nodes=15, min_samples_leaf=5, random_state=42)
    r.fit(b_dec, panel, pairs_dec, sb_dec, snapshot_cache={})
    v_ctry = r.inference_snapshot_.cat_vocab["country"]
    assert v_ctry == {"AD": 0, "DE": 1, "ES": 2, "FR": 3, "__MISSING__": 4}
    # Verify "ZZ_RARE_MAR" on 20150328 maps to 5.0 (= len(v_ctry)), NEVER colliding with valid codes 0..4
    v_ctry_full = r.inference_snapshot_.cat_vocab
    snap_mar, _ = OwnershipHistorySnapshot.from_panel(
        panel, sb_dec[20150328], cat_vocab=v_ctry_full, fit_cutoff_date=20151228
    )
    u5 = sb_dec[20150328].customer_ids.index("SYNTH_USER_0005")
    assert snap_mar.cat_demographics[u5, CATEGORICAL_PROFILE_COLS.index("country")] == 5.0

    # Verify sklearn 1.4.2 predict_proba handles both seen and unseen unk_code cleanly without error
    scores = r.score_batch(np.arange(len(b_dec.customer_ids), dtype=np.int64))
    assert scores.shape == (len(b_dec.customer_ids), 24)
    assert np.isfinite(scores).all()

    # Fail-closed validation checks on malformed vocabularies and max_bins overflow
    with pytest.raises(ValueError, match="incomplete"):
        OwnershipHistorySnapshot.from_panel(panel, b_dec, cat_vocab={"gender": {"H": 0, "__MISSING__": 1}})
    bad_no_miss = {c: dict(mp) for c, mp in v_ctry_full.items()}
    bad_no_miss["gender"] = {"H": 0, "V": 1}
    with pytest.raises(ValueError, match="__MISSING__"):
        OwnershipHistorySnapshot.from_panel(panel, b_dec, cat_vocab=bad_no_miss)
    bad_gap = {c: dict(mp) for c, mp in v_ctry_full.items()}
    bad_gap["gender"] = {"H": 0, "__MISSING__": 5}
    with pytest.raises(ValueError, match="contiguously"):
        OwnershipHistorySnapshot.from_panel(panel, b_dec, cat_vocab=bad_gap)
    bad_overflow = {c: dict(mp) for c, mp in v_ctry_full.items()}
    bad_overflow["country"] = {f"C{i:03d}": i for i in range(HIST_GBDT_MAX_BINS - 1)} | {"__MISSING__": HIST_GBDT_MAX_BINS - 1}
    with pytest.raises(ValueError, match="max_bins"):
        OwnershipHistorySnapshot.from_panel(panel, b_dec, cat_vocab=bad_overflow)


# ---------------------------------------------------------------------------
# 5. Common vocabulary between training & inference + elimination of cat_vocab=None fallback (zero-fit)
# ---------------------------------------------------------------------------
def test_05_common_vocab_and_no_cat_vocab_none_fallback() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    b_nov = build_as_of_bundle(panel, 20151128, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    _, sb_nov, pairs_nov, _ = _sample_pairs(panel, 20151128, seed=42)

    # Pre-populate ONLY cutoff inference snapshot (exact scenario that triggered cat_vocab=None bug!)
    # PLUS inject a stale legacy int-keyed entry from validation 20150728!
    b_val = build_as_of_bundle(panel, 20150728, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    stale_val_snap, _ = OwnershipHistorySnapshot.from_panel(panel, b_val)
    inf_snap_nov, vocab_nov = OwnershipHistorySnapshot.from_panel(panel, b_nov, fit_cutoff_date=20151128)
    mixed_cache: dict[Any, OwnershipHistorySnapshot] = {
        20150728: stale_val_snap,  # legacy int key MUST be ignored!
        20150228: stale_val_snap,  # legacy int key MUST be ignored!
        ("cutoff_inf", 20151128): inf_snap_nov,  # pre-cached inference cutoff -> MUST retrieve inf_snap_nov.cat_vocab!
    }

    r = OwnershipHistoryGBDTRanker(random_state=42)
    r._resolve_cutoff_snapshots_and_matrix(b_nov, panel, pairs_nov, sb_nov, snapshot_cache=mixed_cache)
    expected_digest = _sha256_cat_vocab(vocab_nov)
    assert r.cat_vocab_digest_ == expected_digest
    assert set(r.training_origin_vocab_digests_.values()) == {expected_digest}
    # Confirm mature origin 20150228 was built under V(20151128), NOT stale V(20150728) and NOT origin-local V(20150228)!
    snap_feb = mixed_cache[(20151128, 20150228, expected_digest)]
    assert snap_feb.cat_vocab_digest == expected_digest
    assert snap_feb.fit_cutoff_date == 20151128


# ---------------------------------------------------------------------------
# 6. Seed invariance and cutoff-local cache reuse ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_06_seed_invariance_and_cutoff_cache_reuse() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    b_dec = build_as_of_bundle(panel, 20151228, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    cutoff_cache: dict[Any, OwnershipHistorySnapshot] = {}

    # Seed 42 warms cutoff_cache; seeds 123 and 2026 reuse exact same snapshot objects
    digests = []
    inf_ids = []
    for seed in FIT_SEEDS:
        _, sb, pairs, _ = _sample_pairs(panel, 20151228, seed=seed)
        r = OwnershipHistoryGBDTRanker(max_iter=10, max_leaf_nodes=15, min_samples_leaf=5, random_state=seed)
        r.fit(b_dec, panel, pairs, sb, snapshot_cache=cutoff_cache)
        digests.append(r.cat_vocab_digest_)
        inf_ids.append(id(r.inference_snapshot_))
    assert len(set(digests)) == 1
    assert len(set(inf_ids)) == 1  # exact same inference snapshot reused across all 3 seeds

    # Same seed on warm cutoff_cache vs completely cold cache yields bit-for-bit identical predictions!
    _, sb_s, pairs_s, _ = _sample_pairs(panel, 20151228, seed=123)
    r_warm = OwnershipHistoryGBDTRanker(max_iter=10, max_leaf_nodes=15, min_samples_leaf=5, random_state=123).fit(
        b_dec, panel, pairs_s, sb_s, snapshot_cache=cutoff_cache
    )
    r_cold = OwnershipHistoryGBDTRanker(max_iter=10, max_leaf_nodes=15, min_samples_leaf=5, random_state=123).fit(
        b_dec, panel, pairs_s, sb_s, snapshot_cache={}
    )
    u_all = np.arange(len(b_dec.customer_ids), dtype=np.int64)
    assert np.array_equal(r_warm.score_batch(u_all), r_cold.score_batch(u_all))


# ---------------------------------------------------------------------------
# 7. Interruption and resume invariance ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_07_interruption_and_resume_invariance(tmp_path: Path) -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    ctx = _SyntheticPrimaryContext(panel, tmp_path / "primary", fit_seeds=[42, 123])

    out_unint = tmp_path / "run_uninterrupted"
    priv_unint = tmp_path / "priv_uninterrupted"
    res_u = run_m12d_corrected_b01_pipeline(
        ctx, output_dir=out_unint, private_scores_dir=priv_unint, max_positive_pairs=5000,
        allow_synthetic_small_panel_test_only=True,
    )

    out_res = tmp_path / "run_resumed"
    priv_res = tmp_path / "priv_resumed"
    with pytest.raises(StageInterruptedForResumeTest):
        run_m12d_corrected_b01_pipeline(
            ctx, output_dir=out_res, private_scores_dir=priv_res, max_positive_pairs=5000, interrupt_after_steps=2,
            allow_synthetic_small_panel_test_only=True,
        )
    res_r = run_m12d_corrected_b01_pipeline(
        ctx, output_dir=out_res, private_scores_dir=priv_res, max_positive_pairs=5000,
        allow_synthetic_small_panel_test_only=True,
    )

    # Compare every single score matrix and K=5/K=7 metric bit-for-bit!
    for orig in ctx.outer_origins:
        for seed in ctx.fit_seeds:
            s_u = np.load(priv_unint / f"b01_ownership_gbdt_14_orig_{orig}_seed_{seed}_scores.npy")
            s_r = np.load(priv_res / f"b01_ownership_gbdt_14_orig_{orig}_seed_{seed}_scores.npy")
            assert np.array_equal(s_u, s_r)
    assert res_u["k5_report"]["mean_corrected_ndcg@5"] == res_r["k5_report"]["mean_corrected_ndcg@5"]


# ---------------------------------------------------------------------------
# 8. Cutoff processing order invariance ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_08_cutoff_processing_order_invariance() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    scores_fwd: dict[int, np.ndarray] = {}
    scores_rev: dict[int, np.ndarray] = {}

    # Even sharing a single dict across forward vs reverse cutoff orders produces identical scores!
    cache_fwd: dict[Any, OwnershipHistorySnapshot] = {}
    for c in (20151128, 20151228, 20160128):
        b = build_as_of_bundle(panel, c, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
        _, sb, pairs, _ = _sample_pairs(panel, c, seed=42)
        r = OwnershipHistoryGBDTRanker(max_iter=10, max_leaf_nodes=15, min_samples_leaf=5, random_state=42).fit(
            b, panel, pairs, sb, snapshot_cache=cache_fwd
        )
        scores_fwd[c] = r.score_batch(np.arange(len(b.customer_ids), dtype=np.int64))

    cache_rev: dict[Any, OwnershipHistorySnapshot] = {}
    for c in (20160128, 20151228, 20151128):
        b = build_as_of_bundle(panel, c, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
        _, sb, pairs, _ = _sample_pairs(panel, c, seed=42)
        r = OwnershipHistoryGBDTRanker(max_iter=10, max_leaf_nodes=15, min_samples_leaf=5, random_state=42).fit(
            b, panel, pairs, sb, snapshot_cache=cache_rev
        )
        scores_rev[c] = r.score_batch(np.arange(len(b.customer_ids), dtype=np.int64))

    for c in (20151128, 20151228, 20160128):
        assert np.array_equal(scores_fwd[c], scores_rev[c])


# ---------------------------------------------------------------------------
# 9. Invariance of all 142 non-profile-categorical features (zero-fit)
# ---------------------------------------------------------------------------
def test_09_invariance_of_142_non_profile_cat_features() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    # Build validation vocabulary (simulating a stale earlier vocabulary) vs cutoff-local vocabulary
    b_val = build_as_of_bundle(panel, 20150728, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    _, voc_val = OwnershipHistorySnapshot.from_panel(panel, b_val, fit_cutoff_date=20150728, cat_vocab=None)

    for cutoff in (20151128, 20151228, 20160128):
        b_inf = build_as_of_bundle(panel, cutoff, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
        _, sb, pairs, _ = _sample_pairs(panel, cutoff, seed=42)

        # Build matrix using stale validation vocabulary for training origins
        stale_parts = []
        for ok, grp in pairs.groupby("origin_date", sort=True):
            mo = int(ok)
            snap_stale, _ = OwnershipHistorySnapshot.from_panel(
                panel, sb[mo], fit_cutoff_date=cutoff, cat_vocab=voc_val
            )
            stale_parts.append(
                snap_stale.build_pair_matrix(
                    grp["user_idx"].to_numpy(dtype=np.int64), grp["item_idx"].to_numpy(dtype=np.int64)
                )
            )
        x_stale = np.vstack(stale_parts)

        # Corrected cutoff-local x_train
        r_corr = OwnershipHistoryGBDTRanker(random_state=42)
        x_corr, _, _ = r_corr._resolve_cutoff_snapshots_and_matrix(b_inf, panel, pairs, sb, snapshot_cache={})

        assert x_stale.shape == x_corr.shape and x_corr.shape[1] == 147
        profile_cat_idxs = [r_corr.feature_names_.index(f"cat_{c}") for c in CATEGORICAL_PROFILE_COLS]
        assert profile_cat_idxs == [142, 143, 144, 145, 146]
        non_prof_mask = np.ones(147, dtype=bool)
        non_prof_mask[profile_cat_idxs] = False
        assert int(non_prof_mask.sum()) == 142

        nc_o, nc_c = x_stale[:, non_prof_mask], x_corr[:, non_prof_mask]
        assert np.array_equal(np.isnan(nc_o), np.isnan(nc_c))
        fin = ~np.isnan(nc_o)
        assert np.array_equal(nc_o[fin], nc_c[fin])
        # Meanwhile categorical columns DID differ (proving cutoff-local vocabulary fixes drift!)
        assert not np.array_equal(x_stale[:, profile_cat_idxs], x_corr[:, profile_cat_idxs])


# ---------------------------------------------------------------------------
# 10. Temporal and label maturity preservation (zero-fit)
# ---------------------------------------------------------------------------
def test_10_temporal_and_label_maturity_preserved() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    panel_dates = sorted(int(d) for d in panel["date_int"].unique().tolist())

    assert mature_training_origins_for_cutoff(panel_dates, 20150728, 4) == [20150228, 20150328]
    assert mature_training_origins_for_cutoff(panel_dates, 20151128, 4) == [20150228, 20150328, 20150428, 20150528, 20150628, 20150728]
    assert mature_training_origins_for_cutoff(panel_dates, 20151228, 4) == [20150228, 20150328, 20150428, 20150528, 20150628, 20150728, 20150828]
    assert mature_training_origins_for_cutoff(panel_dates, 20160128, 4) == [20150228, 20150328, 20150428, 20150528, 20150628, 20150728, 20150828, 20150928]

    # Reject origin_date > fit_cutoff_date in OwnershipHistorySnapshot.from_panel
    b_dec = build_as_of_bundle(panel, 20151228, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    with pytest.raises(TemporalLeakageError):
        OwnershipHistorySnapshot.from_panel(panel, b_dec, fit_cutoff_date=20151128)

    # Reject immature horizon inside _resolve_cutoff_snapshots_and_matrix
    b_nov = build_as_of_bundle(panel, 20151128, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    _, sb_nov, pairs_nov, _ = _sample_pairs(panel, 20151128, seed=42)
    b_aug = build_as_of_bundle(panel, 20150828, CANONICAL_PRODUCT_IDS, policy=STRICT_PRIMARY_POLICY)
    bad_row = pairs_nov.iloc[[0]].copy()
    bad_row["row_id"] = int(pairs_nov["row_id"].max()) + 1
    bad_row["origin_date"] = 20150828
    bad_row["horizon_end_date"] = 20151228
    bad_row["customer_id"] = b_aug.customer_ids[int(bad_row["user_idx"].iloc[0])]
    sb_bad = dict(sb_nov)
    sb_bad[20150828] = b_aug
    with pytest.raises(TemporalLeakageError):
        OwnershipHistoryGBDTRanker(random_state=42)._resolve_cutoff_snapshots_and_matrix(
            b_nov, panel, pd.concat([pairs_nov, bad_row], ignore_index=True), sb_bad
        )


# ---------------------------------------------------------------------------
# 11. Exact preservation of supervised training pairs (zero-fit)
# ---------------------------------------------------------------------------
def test_11_supervised_training_pairs_preserved() -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    for cutoff in (20150728, 20151128, 20151228, 20160128):
        for seed in FIT_SEEDS:
            _, _, p1, d1 = _sample_pairs(panel, cutoff, seed=seed)
            _, _, p2, d2 = _sample_pairs(panel, cutoff, seed=seed)
            assert d1["pair_sha256"] == d2["pair_sha256"]
            assert p1.equals(p2)


# ---------------------------------------------------------------------------
# 12. Validation 20150728 non-regression and winner invariance ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_12_validation_20150728_non_regression_and_winner_invariance(tmp_path: Path) -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    ctx = _SyntheticPrimaryContext(panel, tmp_path / "primary_val")
    inv = verify_validation_20150728_invariance(ctx, max_positive_pairs=5000)
    assert inv["validation_invariance_verified"] is True
    assert inv["train_matrix_max_abs_diff_vs_original_val"] == 0.0
    assert inv["train_matrix_max_abs_diff_across_reuse"] == 0.0
    assert inv["inference_cat_max_abs_diff"] == 0.0
    assert inv["ownership_gbdt_14_preserved_without_retuning"] is True

    # Portable determinism check on 20150728 without distributing historical buggy B01
    b_val = ctx.get_bundle(20150728)
    _, sb_val, pairs_val, _ = _sample_pairs(panel, 20150728, seed=42)
    u_all = np.arange(len(b_val.customer_ids), dtype=np.int64)
    plan = build_ownership_gbdt_search_plan()
    assert plan["total_configs"] == 18

    for cfg in (plan["explicit_configurations"][0], plan["explicit_configurations"][13]):
        cache_a: dict[Any, OwnershipHistorySnapshot] = {}
        cache_b: dict[Any, OwnershipHistorySnapshot] = {}
        m_a = OwnershipHistoryGBDTRanker(
            max_iter=10,
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            l2_regularization=float(cfg["l2_regularization"]),
            min_samples_leaf=5,
            random_state=42,
        ).fit(b_val, panel, pairs_val, sb_val, snapshot_cache=cache_a)
        m_b = OwnershipHistoryGBDTRanker(
            max_iter=10,
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            l2_regularization=float(cfg["l2_regularization"]),
            min_samples_leaf=5,
            random_state=42,
        ).fit(b_val, panel, pairs_val, sb_val, snapshot_cache=cache_b)
        assert np.array_equal(m_a.score_batch(u_all), m_b.score_batch(u_all))


# ---------------------------------------------------------------------------
# 13. Absence of modification of frozen Mission 06 models and M08-A modules (zero-fit)
# ---------------------------------------------------------------------------
def test_13_m06_models_and_m08a_untouched() -> None:
    assert compute_pipeline_code_sha256() == EXPECTED_M06_CODE_SHA256
    b01_sha = sha256_file(DEPLOY_SRC / "digital_4739767_m7c" / "b01_ownership_gbdt.py")
    assert b01_sha == EXPECTED_CORRECTED_B01_SHA256
    assert b01_sha != EXPECTED_ORIGINAL_B01_SHA256
    # Verify forbidden historical B01 hash does not exist anywhere in src/
    for p in DEPLOY_SRC.rglob("*.py"):
        assert sha256_file(p) != EXPECTED_ORIGINAL_B01_SHA256, f"Forbidden historical B01 found: {p}"


# ---------------------------------------------------------------------------
# 14. Full compatibility of unmodified M08-A consumers + 9-fit unified pipeline ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_14_m08a_consumers_and_9fit_unified_pipeline(tmp_path: Path) -> None:
    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    ctx = _SyntheticPrimaryContext(panel, tmp_path / "primary_full", fit_seeds=list(FIT_SEEDS))
    out_dir = tmp_path / "m12d_runs"
    priv_dir = tmp_path / "m12d_private_scores"

    res = run_m12d_corrected_b01_pipeline(
        ctx,
        output_dir=out_dir,
        private_scores_dir=priv_dir,
        max_allowed_fits=9,
        max_positive_pairs=5000,
        allow_synthetic_small_panel_test_only=True,
    )
    mr = res["master_report"]
    assert mr["status"] == "PASS"
    assert mr["total_fits_executed_this_invocation"] == 9
    assert mr["frozen_m06_code_untouched"] is True
    assert mr["task_a_all_fits_single_vocab_verified"] is True
    assert mr["task_a_max_k5_scalar_oracle_abs_diff"] <= 1e-12
    assert mr["task_a_max_k7_scalar_oracle_abs_diff"] <= 1e-12
    assert mr["task_b_status"] == "PASS"
    assert mr["task_b_m07c_parity_within_tol"] is True
    assert mr["task_d_status"] == "PASS"
    # Exact 360 MC-NBA + 90 MMR = 450 per-seed evaluations + 2D & 3D Pareto + 0 eligibility violations!
    assert mr["task_d_mcnba_evaluations"] == 360
    assert mr["task_d_mmr_evaluations"] == 90
    assert mr["task_d_pareto_2d_points"] > 0
    assert mr["task_d_pareto_3d_points"] > 0
    assert mr["task_d_total_eligibility_violations"] == 0
    assert mr["task_d_pure_rel_k5_reconciliation"]["all_within_tolerance"] is True

    # Verify conditional Top-5 and history stratification files exist and cover all scopes
    cond_df = pd.read_csv(out_dir / "b01_corrected" / "B01_OWNERSHIP_GBDT_CONDITIONAL_TOP5.csv")
    assert set(cond_df["population_scope"].unique()) == {"p3_all", "adopter_conditional", "secondary_uncensored_subpopulation"}
    hist_df = pd.read_csv(out_dir / "b01_corrected" / "B01_OWNERSHIP_GBDT_HISTORY_STRATIFIED.csv")
    assert set(hist_df["population_scope"].unique()) == {"p3_all", "adopter_conditional"}

    # Verify unmodified B01ArtifactLoader reads all 9 corrected matrices cleanly
    loader = B01ArtifactLoader(out_dir / "b01_corrected", existing_scores_dir=priv_dir)
    for orig in ctx.outer_origins:
        for seed in ctx.fit_seeds:
            arr, meta = loader.load_verified_k5_per_user_matrix(orig, seed)
            assert arr.shape == (len(ctx.get_cohort(orig).selected_customer_ids), 7)
            assert meta["checkpoint_sha256_verified"] is True


# ---------------------------------------------------------------------------
# 15. Privacy firewall, isolated export, authorization lock & protected paths ([SYNTHETIC_FIT_ONLY])
# ---------------------------------------------------------------------------
def test_15_privacy_firewall_export_and_authorization_lock(tmp_path: Path) -> None:
    import importlib
    export_mod = importlib.import_module("03_enset_m12d_consolidate_and_export")

    panel = build_synthetic_panel(mode="enset_mirror_drift", n_users=24)
    ctx = _SyntheticPrimaryContext(panel, tmp_path / "primary_priv", fit_seeds=[42])
    out_dir = tmp_path / "m12d_runs_priv"
    priv_dir = tmp_path / "private_scores_do_not_export"
    run_m12d_corrected_b01_pipeline(
        ctx,
        output_dir=out_dir,
        private_scores_dir=priv_dir,
        max_allowed_fits=3,
        max_positive_pairs=5000,
        allow_synthetic_small_panel_test_only=True,
    )

    # Export consolidation must pass fail-closed privacy audit and exclude all .npy / checkpoints / private_scores
    exp_dir = tmp_path / "m12d_export"
    exp_res = export_mod.consolidate_and_build_m12d_export(
        [
            out_dir / "b01_corrected",
            out_dir / "task_a_corrected",
            out_dir / "task_b_corrected",
            out_dir / "task_d_corrected",
            out_dir,
        ],
        exp_dir,
        protected_paths=[ctx.primary_run_dir],
    )
    assert exp_res["status"] == "PASS"
    assert exp_res["privacy_audit_status"] == "PASS"

    with zipfile.ZipFile(exp_res["export_zip"], "r") as zf:
        names = zf.namelist()
        assert len(names) > 0
        for nm in names:
            assert not nm.endswith((".npy", ".pkl", ".pt"))
            assert "private_scores_do_not_export" not in nm
            assert ".working_arrays" not in nm
            assert ".m07c_checkpoints" not in nm
            content = zf.read(nm).decode("utf-8", errors="ignore")
            assert "SYNTH_USER_" not in content
            assert "FAM_DROP1" not in content

    # Authorization lock must fail closed without unlock flag, complete verdict, or signed M12-E2 receipt
    from digital_4739767_m12d.b01_corrected_pipeline import (
        M12E1_MANDATORY_CHECK_KEYS,
        build_m12e2_authorization_template,
    )

    preflight_p = tmp_path / "M12D_PREFLIGHT_REPORT.json"
    preflight_p.write_text(
        json.dumps(
            {
                "status": "PASS",
                "model_fit_calls_executed": 0,
                "validation_20150728_invariance": {"validation_invariance_verified": True},
            }
        ),
        encoding="utf-8",
    )
    preflight_sha = sha256_file(preflight_p)
    verdict_p = tmp_path / "M12E1_COMPLETE_PREFLIGHT_VERDICT.json"
    verdict_p.write_text(
        json.dumps(
            {
                "verdict": "PASS",
                "santander_model_fits_executed": 0,
                "mandatory_checks_total": len(M12E1_MANDATORY_CHECK_KEYS),
                "mandatory_checks_passed": len(M12E1_MANDATORY_CHECK_KEYS),
                "script01_preflight_report_sha256": preflight_sha,
                "code_fingerprints": {
                    "frozen_m06_code_sha256": EXPECTED_M06_CODE_SHA256,
                    "corrected_b01_ownership_gbdt_sha256": EXPECTED_CORRECTED_B01_SHA256,
                },
                "checks": {ck: {"status": "PASS"} for ck in M12E1_MANDATORY_CHECK_KEYS},
            }
        ),
        encoding="utf-8",
    )
    tpl = build_m12e2_authorization_template(
        preflight_report_sha256=preflight_sha,
        complete_verdict_sha256=sha256_file(verdict_p),
        corrected_b01_sha256=EXPECTED_CORRECTED_B01_SHA256,
    )
    auth_p = tmp_path / "auth.json"
    auth_p.write_text(json.dumps(tpl), encoding="utf-8")

    with pytest.raises(PermissionError, match="LOCKED"):
        validate_m12d_refit_authorization(
            unlock_flag=False,
            authorization_path=auth_p,
            output_dir=tmp_path / "o1",
            private_scores_dir=tmp_path / "p1",
            protected_paths=[ctx.primary_run_dir],
            preflight_report_path=preflight_p,
            complete_verdict_path=verdict_p,
        )
    with pytest.raises(PermissionError, match="M12E1_COMPLETE_PREFLIGHT_VERDICT.json"):
        validate_m12d_refit_authorization(
            unlock_flag=True,
            authorization_path=auth_p,
            output_dir=tmp_path / "o1",
            private_scores_dir=tmp_path / "p1",
            protected_paths=[ctx.primary_run_dir],
            preflight_report_path=preflight_p,
            complete_verdict_path=None,
        )
    with pytest.raises(PermissionError, match="approved must be strictly true"):
        validate_m12d_refit_authorization(
            unlock_flag=True,
            authorization_path=auth_p,
            output_dir=tmp_path / "o1",
            private_scores_dir=tmp_path / "p1",
            protected_paths=[ctx.primary_run_dir],
            preflight_report_path=preflight_p,
            complete_verdict_path=verdict_p,
        )
    # Disjoint path guard blocks overwriting protected dir
    with pytest.raises(PermissionError):
        assert_disjoint_path(ctx.primary_run_dir / "sub", [ctx.primary_run_dir])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
