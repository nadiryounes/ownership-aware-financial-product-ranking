"""Cohort construction for protocols P0, P1, P2, and P3 (Mission 04C, fixes M04-03).

Fixes M04-03: describe_p3_followup_slices() produces a strict 4-way mutually
exclusive partition summing identically to cohort_users, distinguishing uncensored
versus censored follow-up and explicitly defining the observed vs uncensored estimands.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from .constants import (
    COHORT_SEED,
    P0_HISTORICAL_HPRR_NDCG5,
    P0_HISTORICAL_MCNBA_NDCG5,
    P1_CORRECTED_HPRR_NDCG5,
    P1_CORRECTED_MCNBA_NDCG5,
    P2_CONDITIONAL_HPRR_NDCG5,
    P2_CONDITIONAL_MCNBA_NDCG5,
    STATE_UNKNOWN,
)
from .temporal_panel import AsOfBundle, HorizonOutcomes


@dataclass(frozen=True)
class ProtocolDefinition:
    protocol_id: str
    name: str
    uses_future_selection: bool
    keeps_empty_truth_in_denominator: bool
    description: str
    reference_n_users: int | None
    reference_hprr_ndcg5: float | None
    reference_mcnba_ndcg5: float | None


PROTOCOL_SPECS: dict[str, ProtocolDefinition] = {
    "P0": ProtocolDefinition(
        protocol_id="P0",
        name="Historical reproduction",
        uses_future_selection=True,
        keeps_empty_truth_in_denominator=True,
        description="Original 10,000 future-adopter cohort with historical unmasked ground truth (traceability only).",
        reference_n_users=10000,
        reference_hprr_ndcg5=P0_HISTORICAL_HPRR_NDCG5,
        reference_mcnba_ndcg5=P0_HISTORICAL_MCNBA_NDCG5,
    ),
    "P1": ProtocolDefinition(
        protocol_id="P1",
        name="Historical reevaluation with corrected ground truth (Mission 02 Protocol A)",
        uses_future_selection=True,
        keeps_empty_truth_in_denominator=True,
        description="Unchanged historical lists on 10,000 canonical users with R_corrected = R intersect C; zeros on empty truth.",
        reference_n_users=10000,
        reference_hprr_ndcg5=P1_CORRECTED_HPRR_NDCG5,
        reference_mcnba_ndcg5=P1_CORRECTED_MCNBA_NDCG5,
    ),
    "P2": ProtocolDefinition(
        protocol_id="P2",
        name="Conditional non-empty corrected cohort (Mission 02 Protocol B)",
        uses_future_selection=True,
        keeps_empty_truth_in_denominator=False,
        description="Unchanged historical lists restricted to 7,927 canonical users with |R_corrected| > 0 (not a model improvement).",
        reference_n_users=7927,
        reference_hprr_ndcg5=P2_CONDITIONAL_HPRR_NDCG5,
        reference_mcnba_ndcg5=P2_CONDITIONAL_MCNBA_NDCG5,
    ),
    "P3": ProtocolDefinition(
        protocol_id="P3",
        name="Primary cutoff-defined future-independent cohort",
        uses_future_selection=False,
        keeps_empty_truth_in_denominator=True,
        description=(
            "Population defined exclusively at exact cutoff date with known 24-product ownership and >=1 "
            "eligible unowned candidate, independent of future acquisitions or future follow-up. "
            "Primary estimand evaluates observed eligible acquisitions on the fixed cutoff cohort; "
            "secondary estimand evaluates the uncensored complete-follow-up subpopulation."
        ),
        reference_n_users=None,
        reference_hprr_ndcg5=None,
        reference_mcnba_ndcg5=None,
    ),
}


@dataclass
class P3CohortDefinition:
    origin_date: int
    cohort_seed: int
    max_users: int | None
    selected_user_indices: np.ndarray
    selected_customer_ids: tuple[str, ...]
    eligible_population_size: int
    total_as_of_users: int
    excluded_stale_snapshot: int
    excluded_unknown_ownership: int
    excluded_zero_candidates: int
    excluded_min_history: int
    cohort_sha256: str
    denominator_rule: str = "fixed_p3_cohort_observed_acquisitions_estimand"

    def summary(self) -> dict:
        return {
            "protocol": "P3",
            "origin_date": self.origin_date,
            "cohort_seed": self.cohort_seed,
            "max_users": self.max_users,
            "selected_users": int(len(self.selected_user_indices)),
            "eligible_population_size": self.eligible_population_size,
            "total_as_of_users": self.total_as_of_users,
            "excluded_stale_snapshot": self.excluded_stale_snapshot,
            "excluded_unknown_ownership": self.excluded_unknown_ownership,
            "excluded_zero_candidates": self.excluded_zero_candidates,
            "excluded_min_history": self.excluded_min_history,
            "cohort_sha256": self.cohort_sha256,
            "denominator_rule": self.denominator_rule,
            "future_selection_used": False,
        }


def build_p3_cohort(
    bundle: AsOfBundle,
    max_users: int | None = 10000,
    cohort_seed: int = COHORT_SEED,
    require_exact_snapshot: bool = True,
    require_all_24_known: bool = True,
    min_prior_months_observed: int = 1,
) -> P3CohortDefinition:
    bundle.assert_no_future_leakage()
    n_total = len(bundle.customer_ids)
    mask = np.ones(n_total, dtype=bool)

    if require_exact_snapshot:
        stale_excl = int((mask & ~bundle.exact_snapshot_mask).sum())
        mask &= bundle.exact_snapshot_mask
    else:
        stale_excl = 0

    if require_all_24_known:
        has_unknown = (bundle.ownership_state == STATE_UNKNOWN).any(axis=1)
        unk_excl = int((mask & has_unknown).sum())
        mask &= ~has_unknown
    else:
        unk_excl = 0

    cand_source = bundle.eligible_candidates if require_exact_snapshot else bundle.carried_forward_candidates
    has_cand = cand_source.any(axis=1)
    zero_cand_excl = int((mask & ~has_cand).sum())
    mask &= has_cand

    if min_prior_months_observed > 1:
        hist_ok = bundle.months_observed_count >= int(min_prior_months_observed)
        hist_excl = int((mask & ~hist_ok).sum())
        mask &= hist_ok
    else:
        hist_excl = 0

    eligible_idx = np.flatnonzero(mask)
    eligible_n = int(len(eligible_idx))

    if max_users is not None and eligible_n > int(max_users):
        rng = np.random.default_rng(int(cohort_seed))
        chosen = np.sort(rng.choice(eligible_idx, size=int(max_users), replace=False)).astype(np.int64)
    else:
        chosen = eligible_idx.astype(np.int64)

    chosen_ids = tuple(bundle.customer_ids[int(i)] for i in chosen)
    cohort_hash = hashlib.sha256("\n".join(chosen_ids).encode("utf-8")).hexdigest()

    return P3CohortDefinition(
        origin_date=bundle.origin_date,
        cohort_seed=int(cohort_seed),
        max_users=max_users,
        selected_user_indices=chosen,
        selected_customer_ids=chosen_ids,
        eligible_population_size=eligible_n,
        total_as_of_users=n_total,
        excluded_stale_snapshot=stale_excl,
        excluded_unknown_ownership=unk_excl,
        excluded_zero_candidates=zero_cand_excl,
        excluded_min_history=hist_excl,
        cohort_sha256=cohort_hash,
    )


def describe_p3_followup_slices(
    cohort: P3CohortDefinition,
    bundle: AsOfBundle,
    outcomes: HorizonOutcomes,
) -> dict:
    """Compute a strictly mutually exclusive 4-way partition of the fixed P3 cohort (M04-03)."""
    if outcomes.origin_date != cohort.origin_date:
        raise ValueError("Cohort origin_date does not match outcomes origin_date")
    idx = cohort.selected_user_indices
    n = int(len(idx))

    censored = outcomes.censored_mask[idx]
    uncensored = ~censored
    has_target = outcomes.corrected_targets[idx].any(axis=1)

    # Strict 4-way mutually exclusive & exhaustive partition
    g1_uncensored_acq = uncensored & has_target
    g2_uncensored_no_acq = uncensored & (~has_target)
    g3_censored_acq = censored & has_target
    g4_censored_no_acq = censored & (~has_target)

    c1 = int(g1_uncensored_acq.sum())
    c2 = int(g2_uncensored_no_acq.sum())
    c3 = int(g3_censored_acq.sum())
    c4 = int(g4_censored_no_acq.sum())
    if (c1 + c2 + c3 + c4) != n:
        raise AssertionError("4-way censoring partition failed mutual exclusivity / exhaustiveness.")

    # Censoring cause breakdown (causes may overlap)
    fu = outcomes.followup_months_observed[idx]
    complete_months = outcomes.complete_followup_mask[idx]
    partial_months = (fu > 0) & (~complete_months)
    zero_months = fu == 0
    horizon_unk = outcomes.horizon_unknown_mask[idx]
    origin_unk = outcomes.origin_unknown_mask[idx]

    missing_prof = bundle.profile_missing_mask[idx]
    no_prior_acq = np.asarray(bundle.interaction_matrix[idx].sum(axis=1)).ravel() == 0

    return {
        "origin_date": cohort.origin_date,
        "cohort_users": n,
        "partition_4way": {
            "uncensored_with_acquisition": c1,
            "uncensored_without_acquisition": c2,
            "censored_with_observed_acquisition": c3,
            "censored_without_observed_acquisition": c4,
            "partition_sum": c1 + c2 + c3 + c4,
            "is_mutually_exclusive_and_exhaustive": (c1 + c2 + c3 + c4) == n,
        },
        "denominators": {
            "primary_fixed_p3_cohort": n,
            "secondary_uncensored_subpopulation": c1 + c2,
            "conditional_observed_adopters": c1 + c3,
        },
        "censoring_diagnostics": {
            "censored_users_total": c3 + c4,
            "uncensored_users_total": c1 + c2,
            "complete_month_count_users": int(complete_months.sum()),
            "complete_month_count_but_unknown_ownership": int((complete_months & (horizon_unk | origin_unk)).sum()),
            "partial_followup_users": int(partial_months.sum()),
            "zero_followup_users": int(zero_months.sum()),
            "horizon_unknown_ownership_users": int(horizon_unk.sum()),
            "origin_unknown_ownership_users": int(origin_unk.sum()),
        },
        # Backward-compatible summary fields (now strictly mutually exclusive!)
        "complete_followup_users_secondary_slice": c1 + c2,
        "partial_followup_users": int(partial_months.sum()),
        "zero_followup_users": int(zero_months.sum()),
        "censored_users_total": c3 + c4,
        "users_with_non_empty_target": c1 + c3,
        "users_with_empty_target_observable_complete_followup": c2,
        "users_with_empty_target_censored_followup": c4,
        "users_with_missing_profile_at_cutoff": int(missing_prof.sum()),
        "users_with_zero_prior_acquisitions": int(no_prior_acq.sum()),
        "estimand_definitions": {
            "primary": (
                "Observed eligible acquisitions on the fixed cutoff-defined P3 cohort (denominator = cohort_users). "
                "Assigning 0 to a censored user reflects absence of an observed acquisition, NOT certainty of zero true acquisition."
            ),
            "secondary": (
                "Uncensored complete-follow-up subpopulation (denominator = uncensored_users_total = c1 + c2). "
                "Future-conditioned diagnostic analysis reported separately from primary P3 metrics."
            ),
        },
    }
