# Scientific Source and Gated Re-execution Guide (Level 2)

This guide documents the scientific code and the requirements for re-executing the experimental pipeline from legally obtained Santander Product Recommendation data (`train_ver2.csv`), while keeping the frozen scientific code (`src/digital_4739767_m4/`, SHA-256 `7150fae9318c1de83d21318ff197ee3d30afb6c8f0c7a641ef0b6f4115c51eb6`) and corrected B01 module (`src/digital_4739767_m7c/b01_ownership_gbdt.py`, SHA-256 `339b63e5c78a0ab1d7f17d8880f3a33c951b152d432da29440ccc78c6de77d31`) completely unmodified.

---

## 1. Prerequisites and Software Environments

| Purpose | Python | Core Packages | Notes |
|---|---|---|---|
| Level 1 aggregate verification | 3.12–3.13 | `requirements/requirements-aggregate.txt` | Zero model fits; no Santander data |
| Level 2 CPU scientific stack | 3.12.3 (ENSET) | `requirements/requirements-training-cpu.txt` | `numpy==1.26.4`, `pandas==2.2.2`, `scipy==1.12.0`, `scikit-learn==1.4.2`, `PyYAML==6.0.3` attested by M06 manifest |
| Level 2 GPU GRU training | 3.12.3 (ENSET) | `requirements/requirements-training-gpu.txt` | Adds `torch==2.11.0+cu128` (attested by M06 on NVIDIA A10) |

Bitwise equivalence across operating systems, CPU BLAS/OpenMP implementations, or CUDA/PyTorch builds is not guaranteed.

```sh
python3.12 -m venv .venv-repro
source .venv-repro/bin/activate
# Optional GPU PyTorch for GRU (adjust index URL for your CUDA runtime):
# python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/requirements-training-cpu.txt
python scripts/verify_release_integrity.py
```

---

## 2. Obtaining Data and Expected Input Schema

1. Download `train_ver2.csv` from the Santander Product Recommendation Kaggle page (`https://www.kaggle.com/competitions/santander-product-recommendation`) in compliance with the competition terms.
2. Store all raw data, manifests, caches, and run outputs **outside** the Git working tree (e.g., `/path/to/local_santander_workspace/`).
3. Required columns read by `digital_4739767_m4.pipeline_runner.load_santander_panel_normalized`:
   - `fecha_dato` (17 monthly dates from `2015-01-28` to `2016-05-28`, parsed to `YYYYMMDD` integers)
   - `ncodpers` (customer identifier; kept strictly in memory/local private state and never exported)
   - Numeric profiles: `age`, `antiguedad` (`seniority_months`, negative sentinel values coerced to `NaN`), `renta` (`income`)
   - Categorical profiles (mapped internally): `sexo` -> `gender`, `pais_residencia` -> `country`, `indrel` -> `family_status`, `ind_empleado` -> `activity`, `segmento` -> `sub_market`
   - 24 binary product ownership columns `ind_<product_id>_ult1` for the canonical 24-product catalog (`ahor_fin`, `aval_fin`, `cco_fin`, `cder_fin`, `cno_fin`, `ctju_fin`, `ctma_fin`, `ctop_fin`, `ctpp_fin`, `deco_fin`, `dela_fin`, `deme_fin`, `ecue_fin`, `fond_fin`, `hip_fin`, `nom_pens`, `nomina`, `plan_fin`, `pres_fin`, `reca_fin`, `recibo`, `tjcr_fin`, `valo_fin`, `viv_fin`).

### Ownership State and Target Construction Rules (`configs/protocol_v2.yaml`)
- Missing ownership entries are preserved as `STATE_UNKNOWN = -1` (and pre-entry months as `STATE_ABSENT = -2`), never silently imputed as `0`.
- Acquisition events require adjacent consecutive monthly observations `O_{ui}(t-1) = 0` and `O_{ui}(t) = 1`.
- Cohort `P3` selects up to `10,000` customers per cutoff (`cohort_seed = 20261130`) requiring an exact cutoff snapshot, all 24 product states known, and at least one non-owned candidate, with zero conditioning on future adoption.
- Validation cutoff: `2015-07-28`; outer evaluation cutoffs: `2015-11-28`, `2015-12-28`, `2016-01-28`; prediction horizon: `4` months; fitting seeds: `42`, `123`, `2026`.

---

## 3. Generating the Local Product Catalog and Manifest

`verify_private_manifest()` in frozen `src/digital_4739767_m4/pipeline_runner.py` requires a verified JSON manifest referencing:
1. `banking_nba_data/santander_raw/train_ver2.csv`
2. `banking_nba_data/santander_prepared_v2/products.csv`

The researcher-defined synthetic product metadata template is provided at `configs/product_catalog_metadata_template.csv` (24 rows; zero Santander customer data; `metadata_origin = researcher_defined_experimental_heuristic`, `regulatory_validated = False`, `monetary_unit = abstract_unit`).

Use the portable adapter `scripts/prepare_local_manifest.py` (which leaves frozen M06 code untouched):

```sh
# For a legally obtained Kaggle train_ver2.csv:
python scripts/prepare_local_manifest.py \
  --mode kaggle \
  --train-csv /path/to/kaggle/train_ver2.csv \
  --data-root /path/to/local_santander_workspace/private_data \
  --copy-train
```

For a zero-Santander local test of manifest verification and end-to-end execution:

```sh
python scripts/prepare_local_manifest.py \
  --mode synthetic-demo \
  --data-root /tmp/m14_demo_data \
  --n-users 60
```

---

## 4. Run-Lock and Authorization Protocol

The frozen M06 launcher (`scripts/run_experiment.py`) and the M12-D/E2 corrected B01 runner (`scripts/enset_operators/02_enset_m12d_run_b01_corrected_9fits.py`) enforce explicit safety locks so real Santander training cannot be triggered accidentally. Historical ENSET authorization receipts are **not** included in this repository and must **not** be forged.

For a reproduction on legally obtained data, the original guards remain mandatory. A raw dataset alone is insufficient for the historical corrective replay.

1. **M06 primary benchmark (8 families, 154 validation configs + 72 outer evaluations + ablations + negative sampling + policies):**
   - `scripts/run_experiment.py --mode scientific-training` requires `--unlock-scientific-training`, `--approve-tie-break-amendment`, and a local Mission-05-format readiness receipt (`--mission05-receipt`) confirming local environment/memory/privacy readiness.
   - The original readiness utilities `verify_enset_environment.py`, `scripts/run_benchmarks.py` and `scripts/consolidate_mission_05_receipt.py` are included. See [MISSION_05_ACCEPTANCE_CRITERIA.md](MISSION_05_ACCEPTANCE_CRITERIA.md). Generate real environment, test, smoke and benchmark evidence before human approval; do not fabricate receipts. These GPU checks have not been repeated for this distribution.
   - Example command structure (only on a validated Linux/Python 3.12/CUDA environment with a genuinely generated readiness receipt):
     ```sh
     python scripts/run_experiment.py \
       --mode scientific-training \
       --search-plan HYPERPARAMETER_SEARCH_PLAN.json \
       --data-root /path/to/local_santander_workspace/private_data \
       --manifest /path/to/local_santander_workspace/private_data/PRIVATE_DATA_INTERNAL_MANIFEST.json \
       --run-dir /path/to/local_santander_workspace/runs/m06_primary \
       --cache-dir /path/to/local_santander_workspace/cache \
       --run-id local_m06_primary \
       --als-solver batched_cpu \
       --gru-backend pytorch \
       --gru-device cuda \
       --gru-min-history-months 2 \
       --ablation-seed-mode primary_3_seeds \
       --policy-seed-mode primary_3_seeds \
       --run-negative-sampling-comparisons \
       --tie-break-policy deterministic_proposed_v2 \
       --approve-tie-break-amendment \
       --unlock-scientific-training \
       --mission05-receipt /path/to/local_santander_workspace/local_readiness_receipt.json
     ```
2. **M07-C Lot A & Lot B post-processing (`scripts/enset_operators/01_enset_inventory_and_integrity.py` .. `06_enset_consolidate_and_export.py`):**
   - Computes validation audit (`VALIDATION_ALL_154_CONFIGS.csv`), independent paired inference (`primary_paired_all_scopes.csv`, `hprr_ablations_all_scopes.csv`), Top-7 recovery, precision ceilings, history stratification, monthly adoption drift, MC-NBA/MMR factorial and 2D/3D Pareto fronts, HPRR blend sensitivity, and positive-cap sensitivity (`B02`).
3. **Corrected complementary Ownership-History GBDT (`ownership_gbdt_14`): exact historical corrective replay.**

   The preserved M12-E2 runner is an authorization-gated forensic replay, not a fresh-start training command. It needs the original B01 private artifacts (pair hashes, validation selection and archived score matrices), the full primary M06 run and cache, the M07-C A04 and B03 Top-7 tables, and, if available, the original M08-A run tree. These are not distributed. A raw Kaggle download alone does not satisfy the historical gate. Do not recreate the buggy B01 implementation or forge receipts to make the gate pass. The scientific model and corrected cutoff-scoped encoding are provided in the source tree; synthetic tests exercise them without Santander data.

   The following command sequence documents the exact operator interface **only for an authorized operator who already has those verified historical artifacts**. All inputs are read-only; new outputs and private scores must be outside the repository and protected historical trees. Define `BASE` as an absolute local workspace, and set the paths below to existing verified artifacts, not placeholders in a real execution.

   ```bash
   BASE=/path/to/local_santander_workspace
   DATA="$BASE/private_data"
   MANIFEST="$DATA/PRIVATE_DATA_INTERNAL_MANIFEST.json"
   PRIMARY="$BASE/runs/m06_primary"
   CACHE="$BASE/cache"
   ORIGINAL="$BASE/archived_original_b01"
   M08A="$BASE/archived_original_m08a"
   A04="$BASE/runs/lot_a/TOP7_METRICS.csv"
   B03="$BASE/runs/lot_b_b03/B03_REGENERATED_TOP7_METRICS.csv"
   PREFLIGHT="$BASE/new_preflight"
   SNAPSHOT="$BASE/preflight_before.json"
   OPS=scripts/enset_operators
   common=(--primary-run-dir "$PRIMARY" --primary-cache-dir "$CACHE"
     --original-b01-run-dir "$ORIGINAL" --m07c-a04-top7-csv "$A04"
     --m07c-b03-top7-csv "$B03" --data-root "$DATA" --manifest "$MANIFEST")
   python "$OPS/04_enset_m12e1_complete_preflight.py" "${common[@]}" \
     --original-m08a-runs-dir "$M08A" --snapshot-historical-hashes --snapshot-out "$SNAPSHOT"
   python "$OPS/01_enset_m12d_preflight_and_auth_template.py" "${common[@]}" \
     --output-dir "$PREFLIGHT"
   python "$OPS/04_enset_m12e1_complete_preflight.py" "${common[@]}" \
     --original-m08a-runs-dir "$M08A" --output-dir "$PREFLIGHT" --pre-snapshot-json "$SNAPSHOT"
   ```

   Inspect the preliminary PASS and complete 14/14 PASS reports, privacy audit and emitted authorization template. Only an authorized human may copy and complete `M12E2_AUTHORIZATION_TEMPLATE.json` with the actual approval fields and bound hashes. A preliminary report alone never authorizes training. After genuine authorization:

   ```bash
   python "$OPS/02_enset_m12d_run_b01_corrected_9fits.py" "${common[@]}" \
     --original-m08a-runs-dir "$M08A" \
     --preflight-report "$PREFLIGHT/M12D_PREFLIGHT_REPORT.json" \
     --complete-verdict "$PREFLIGHT/M12E1_COMPLETE_PREFLIGHT_VERDICT.json" \
     --authorization-json "$BASE/local_b01_auth_signed.json" \
     --unlock-b01-corrected-refit \
     --output-dir "$BASE/runs/m12e2_b01_corrected" \
     --private-scores-dir "$BASE/private_scores_do_not_export"
   ```

   `python "$OPS/03_enset_m12d_consolidate_and_export.py" --help` documents the authorized aggregate-only export interface. Do not distribute raw cache, per-user scores or signed receipts. No fresh-data end-to-end execution of these historical gates is claimed for this release.

---

## 5. Historical Audit (`M02`, Protocols `P0`/`P1`/`P2`) — Explicit Reproducibility Limit

The modules in `src/digital_4739767_m02/` implement exact vectorized and scalar ranking metrics (`metrics_vectorized.py`, `metrics_independent.py`), paired bootstrap/sign-flip inference (`paired_inference.py`), and the historical target-reconciliation audit (`run_audit.py`).

**Explicit limitation:** `run_audit.py` cannot be re-executed from raw `train_ver2.csv` alone because `P0`/`P1`/`P2` audit the **fixed saved recommendation lists** generated during the original v1 submission (`10,000` future adopters, 13 saved historical outputs). Those per-customer saved recommendation lists are private historical artifacts and are not redistributed publicly. Only the aggregate outputs (`data/tables/T2_historical_correction.csv`, `data/supplements/HISTORICAL_PAIRED_INFERENCE.csv`) and the verified metric/inference unit tests (`tests/test_m02_metrics.py`) are distributed.

---

## 6. Synthetic Validation Commands (Zero Santander Data)

```sh
# 1. Verify frozen M06 digest, corrected B01 SHA-256, absence of buggy B01, imports, and SHA256SUMS.txt
python scripts/verify_release_integrity.py

# 2. Verify Level 1 aggregate reproduction
python scripts/reproduce_aggregates.py --output /tmp/m14_agg_check

# 3. Run M06 synthetic smoke test (0 Santander rows)
python scripts/run_experiment.py \
  --mode smoke-synthetic \
  --run-dir /tmp/m14_smoke \
  --gru-backend numpy_reference \
  --disable-persistent-cache

# 4. Run full portable synthetic test suite (M02, M06, M07-C, M08-A, B01 corrected, C12 dual-schema, M14)
PYTHONPATH=src pytest -q tests/
```
