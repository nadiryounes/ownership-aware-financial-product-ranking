# Institutional Operator Scripts (Separated from Portable User Entry Points)

The scripts in this directory (`01_enset_*.py` through `06_enset_*.py` and `04_enset_m12e1_complete_preflight.py`) are the orchestration and verification entry points adapted to the repository layout from those used during the institutional multi-stage execution on the ENSET compute environment:

- **M07-C (`01_enset_inventory_and_integrity.py` .. `06_enset_consolidate_and_export.py`):** Lot A post-processing (validation audit, paired inference reproduction, Top-7 recovery, precision ceilings, history stratification, popularity drift, MC-NBA/MMR factorial & Pareto fronts, HPRR blend audit) and Lot B targeted evaluations.
- **M08-A (`01_enset_m08a_*.py` .. `06_enset_m08a_*.py`):** Complete 9-family Top-7 consolidation, Ownership-History GBDT vs GRU comparison, historical profile recency audit, and Ownership-History GBDT policy factorial/Pareto analysis.
- **M12-D / M12-E1-D / M12-E2 (`01_enset_m12d_*.py` .. `03_enset_m12d_*.py`, `04_enset_m12e1_complete_preflight.py`):** Read-only preflight (14 checks including dual-schema C12 cache verification), manual authorization template generation, authorization-gated 9-fit corrected `ownership_gbdt_14` rerun, and privacy-audited export consolidation.

They are separated from the portable entry points in `scripts/` (`reproduce_aggregates.py`, `run_experiment.py`, `prepare_local_manifest.py`, `verify_release_integrity.py`) because they expect multi-stage checkpoint/cache directory layouts and explicit operator authorization receipts. No personal paths, signed receipts, private caches, or raw data are included.

The wrappers calculate the repository root from their nested directory; the C13 lock probe resolves the adjacent corrected-fit entry point. Only these path adjustments were made; authorization and scientific code are unchanged.
