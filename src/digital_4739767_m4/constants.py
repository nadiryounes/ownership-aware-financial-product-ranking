"""Shared constants, custom exceptions, state codes, seeds, and immutable references."""
from __future__ import annotations

from typing import Final


class TemporalLeakageError(ValueError):
    """Raised whenever future data, immature labels, or post-cutoff objects enter fitting."""


class NotTrainableError(RuntimeError):
    """Raised instead of silently falling back when a requested model cannot be trained."""


class PrivacyViolationError(RuntimeError):
    """Raised when an export or artifact contains forbidden individual data or secrets."""


# Ownership state codes (explicit 3-state representation + ABSENT before observation)
STATE_ABSENT: Final[int] = -2
STATE_UNKNOWN: Final[int] = -1
STATE_NOT_OWNED: Final[int] = 0
STATE_OWNED: Final[int] = 1

STATE_NAMES: Final[dict[int, str]] = {
    STATE_ABSENT: "ABSENT",
    STATE_UNKNOWN: "UNKNOWN",
    STATE_NOT_OWNED: "NOT_OWNED",
    STATE_OWNED: "OWNED",
}

CANONICAL_PRODUCT_IDS: Final[tuple[str, ...]] = (
    "ahor_fin",
    "aval_fin",
    "cco_fin",
    "cder_fin",
    "cno_fin",
    "ctju_fin",
    "ctma_fin",
    "ctop_fin",
    "ctpp_fin",
    "deco_fin",
    "dela_fin",
    "deme_fin",
    "ecue_fin",
    "fond_fin",
    "hip_fin",
    "nom_pens",
    "nomina",
    "plan_fin",
    "pres_fin",
    "reca_fin",
    "recibo",
    "tjcr_fin",
    "valo_fin",
    "viv_fin",
)

COHORT_SEED: Final[int] = 20261130
TUNING_SEED: Final[int] = 314159
FIT_SEEDS: Final[tuple[int, ...]] = (42, 123, 2026)
STATISTICS_SEED: Final[int] = 42

PANEL_MONTHS: Final[tuple[int, ...]] = (
    20150128, 20150228, 20150328, 20150428, 20150528, 20150628,
    20150728, 20150828, 20150928, 20151028, 20151128, 20151228,
    20160128, 20160228, 20160328, 20160428, 20160528,
)
VALIDATION_ORIGIN_PREREGISTERED: Final[int] = 20150728
OUTER_ORIGINS_PREREGISTERED: Final[tuple[int, ...]] = (20151128, 20151228, 20160128)
OUTER_HORIZON_MONTHS: Final[int] = 4

# Reference historical & Mission 02 metrics (immutable)
P0_HISTORICAL_HPRR_NDCG5: Final[float] = 0.5723422329514002
P0_HISTORICAL_MCNBA_NDCG5: Final[float] = 0.5512425429135148
P1_CORRECTED_HPRR_NDCG5: Final[float] = 0.5894574603567414
P1_CORRECTED_MCNBA_NDCG5: Final[float] = 0.567462943
P2_CONDITIONAL_HPRR_NDCG5: Final[float] = 0.7436072415248409
P2_CONDITIONAL_MCNBA_NDCG5: Final[float] = 0.715860910

NUMERIC_PROFILE_COLS: Final[tuple[str, ...]] = ("age", "seniority_months")
CATEGORICAL_PROFILE_COLS: Final[tuple[str, ...]] = (
    "gender",
    "country",
    "family_status",
    "activity",
    "sub_market",
)

FORBIDDEN_POLICY_FEATURES: Final[frozenset[str]] = frozenset(
    {"business_priority", "expected_margin", "contact_cost", "net_value"}
)

FORBIDDEN_EXPORT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "customer_id",
        "customer_ids",
        "ncodpers",
        "user_idx",
        "user_indices",
        "user_ids",
        "recommended_items",
        "relevant_items",
        "per_user_scores",
        "per_user_metrics",
        "per_user_lists",
        "individual_labels",
        "individual_profiles",
        "sampled_pairs",
    }
)

# Canonical scientific execution statuses (M04D-04)
STATUS_COMPLETED: Final[str] = "COMPLETED"
STATUS_PARTIALLY_COMPLETED: Final[str] = "PARTIALLY_COMPLETED"
STATUS_NOT_TRAINABLE: Final[str] = "NOT_TRAINABLE"
STATUS_NOT_EXECUTED: Final[str] = "NOT_EXECUTED"
STATUS_SCIENTIFIC_FAILURE: Final[str] = "SCIENTIFIC_FAILURE"
STATUS_TECHNICAL_FAILURE: Final[str] = "TECHNICAL_FAILURE"

VALID_SCIENTIFIC_STATUSES: Final[frozenset[str]] = frozenset(
    {
        STATUS_COMPLETED,
        STATUS_PARTIALLY_COMPLETED,
        STATUS_NOT_TRAINABLE,
        STATUS_NOT_EXECUTED,
        STATUS_SCIENTIFIC_FAILURE,
        STATUS_TECHNICAL_FAILURE,
    }
)

# Indispensable Santander files verified in private manifest (M04D-01)
REQUIRED_SANTANDER_MANIFEST_FILES: Final[tuple[str, ...]] = (
    "banking_nba_data/santander_raw/train_ver2.csv",
    "banking_nba_data/santander_prepared_v2/products.csv",
)

INTERNAL_PRIVATE_MANIFEST_FILENAME: Final[str] = "enset_private_data/PRIVATE_DATA_INTERNAL_MANIFEST.json"

