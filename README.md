# Ownership-Aware Financial Product Ranking — Reproducibility Package

This repository accompanies the manuscript *Ownership-Aware Financial Product Ranking: A Multi-Cutoff Benchmark and Transparent Re-ranking Policies* (MDPI Digital, manuscript digital-4739767). Authors: Mohamed Rachdi, Younes Nadir, El Habib Benlahmar and Mohamed Azzouazi.

The original software is licensed under [MIT](LICENSE); the aggregate data, figures and third-party materials are governed separately by [DATA_AND_FIGURE_NOTICE.md](DATA_AND_FIGURE_NOTICE.md).

Raw Santander competition data (`train_ver2.csv`), customer identifiers (`ncodpers`), per-customer prediction matrices, private caches, model checkpoints, signed operator authorizations, and peer-review documents are excluded from this repository.

## Two Levels of Reproduction

### Level 1 — Aggregate Results Verification (No Raw Data, Zero Model Fits)

Recomputes the benchmark and policy summary tables (`T3`–`T7`) from the 36 verified aggregate CSVs (`M12-F` / `M12-E2` corrected outputs) to an absolute tolerance of `1e-10`, copies source cohort/historical summaries (`T1`–`T2`), and regenerates the aggregate verification plots (`F3`–`F5`).

```sh
python -m venv .venv-agg
source .venv-agg/bin/activate
python -m pip install -r requirements/requirements-aggregate.txt
python scripts/reproduce_aggregates.py --output reproduced_aggregates
```

- Verified input counts: `81` per-seed Top-5 rows (`9` families x `3` cutoffs x `3` seeds), `162` per-seed Top-7 rows (`9` families x `3` cutoffs x `3` seeds x `2` population scopes), `900` per-seed policy evaluations (`0` eligibility violations).
- Scope boundary: `T1_cohorts.csv`, `T2_historical_correction.csv`, paired bootstrap confidence intervals, and permutation p-values are imported source estimates; `reproduce_aggregates.py` checks aggregate arithmetic consistency rather than re-resampling individual customer rows.
- Figure status: `figures/` contains the five manuscript figures (F1–F5), copied byte-for-byte from the corrected manuscript package. F1/F2 are supplied as fixed SVG diagram sources and PNG renderings. `scripts/reproduce_aggregates.py` regenerates F3–F5 from the aggregate statistics; renderer-dependent visual differences may occur.

### Level 2 — Scientific Source and Synthetic Verification

Re-execution of the main protocol requires legally obtained Santander Product Recommendation data (`train_ver2.csv`) from Kaggle (`https://www.kaggle.com/competitions/santander-product-recommendation`) under the original competition access and usage terms.

See [docs/FULL_REPRODUCTION.md](docs/FULL_REPRODUCTION.md) for the gated procedures and their limitations, including:

1. Exact input schema and four-state ownership semantics (`ABSENT`, `UNKNOWN`, `NOT_OWNED`, `OWNED`).
2. Local product metadata catalog (`configs/product_catalog_metadata_template.csv`) and manifest creation via `scripts/prepare_local_manifest.py`.
3. Primary 8-family benchmark (`src/digital_4739767_m4/`, frozen M06 digest `7150fae9318c1de83d21318ff197ee3d30afb6c8f0c7a641ef0b6f4115c51eb6`) via `scripts/run_experiment.py`.
4. Complementary corrected Ownership-History GBDT (`src/digital_4739767_m7c/b01_ownership_gbdt.py`, SHA-256 `339b63e5c78a0ab1d7f17d8880f3a33c951b152d432da29440ccc78c6de77d31`) and post-processing modules (`src/digital_4739767_m7c/`, `src/digital_4739767_m8a/`, `src/digital_4739767_m12d/`).
5. Run-lock and operator authorization protocol (historical receipts are neither included nor forged).
6. Synthetic smoke run and portable unit/non-regression tests (`0` Santander rows required).

## Quick Verification Without Santander Data

```sh
python -m venv .venv-repro
source .venv-repro/bin/activate
python -m pip install -r requirements/requirements-training-cpu.txt
python scripts/verify_release_integrity.py
python scripts/prepare_local_manifest.py --mode synthetic-demo --data-root /tmp/m14_demo_data --n-users 48
python scripts/run_experiment.py --mode smoke-synthetic --run-dir /tmp/m14_smoke --gru-backend numpy_reference --disable-persistent-cache
PYTHONPATH=src pytest -q tests/
```

## Software Environments

Aggregate verification and model training use separate dependency specifications:

- `requirements/requirements-aggregate.txt` — minimal NumPy/pandas/Matplotlib stack for Level 1 aggregate verification. Tested in M14 preparation on Python `3.13.5` (`numpy 2.3.5`, `pandas 2.2.3`, `matplotlib 3.10.8`) and in the upstream release candidate on Python `3.12` (`numpy 1.26.4`, `pandas 2.2.2`, `matplotlib 3.11.0`).
- `requirements/requirements-training-cpu.txt` — CPU scientific training stack directly attested by the ENSET M06 aggregate manifest (`Python 3.12.3`, `numpy==1.26.4`, `pandas==2.2.2`, `scipy==1.12.0`, `scikit-learn==1.4.2`, `PyYAML==6.0.3`; `xgboost` and `lightgbm` were not installed or used). Helper packages (`matplotlib==3.11.0`, `joblib==1.5.3`, `threadpoolctl==3.6.0`, `pytest==8.4.2`) are pinned from the local verification environment and were not individually attested in the ENSET M06 `software_versions` record.
- `requirements/requirements-training-gpu.txt` — adds `torch==2.11.0+cu128` (directly attested by ENSET M06 on an NVIDIA A10 GPU) for the sequential GRU comparator.

Bitwise numerical identity across different CPU architectures, BLAS/OpenMP builds, operating systems, or GPU/CUDA versions is not promised.

## Repository Layout

- `src/digital_4739767_m4/` — Frozen M06 primary pipeline (14 Python files; `compute_pipeline_code_sha256() == 7150fae9...`).
- `src/digital_4739767_m7c/` — M07-C post-processing and **corrected** B01 ranker (`b01_ownership_gbdt.py`, SHA-256 `339b63e5...`; the superseded historical implementation `f12be6d9...` is excluded).
- `src/digital_4739767_m8a/` — M08-A Top-7, Ownership-History GBDT vs GRU, profile recency, and policy Pareto modules.
- `src/digital_4739767_m12d/` — M12-D/E2 corrected 9-fit Ownership-History GBDT pipeline and consumers.
- `src/digital_4739767_m02/` — M02 historical ownership-consistency evaluation modules (see limitations below).
- `configs/` & root JSON plans — `protocol_v2.yaml`, `HYPERPARAMETER_SEARCH_PLAN.json` (154 configs), `OWNERSHIP_GBDT_SEARCH_PLAN.json` (18 configs), and `configs/product_catalog_metadata_template.csv` (24 researcher-defined synthetic metadata entries).
- `scripts/` — Portable entry points (`reproduce_aggregates.py`, `run_experiment.py`, `prepare_local_manifest.py`, `verify_release_integrity.py`). Institutional ENSET orchestration scripts are kept separately under `scripts/enset_operators/`.
- `data/tables/` & `data/supplements/` — 36 aggregate CSV tables derived from M12-F / M12-E2 corrected runs.
- `tests/` — Portable synthetic unit, adversarial, B01 non-regression, C12 dual-schema cache, and release integrity tests.
- `docs/` — [FULL_REPRODUCTION.md](docs/FULL_REPRODUCTION.md), [FILE_INVENTORY_AND_PROVENANCE.md](docs/FILE_INVENTORY_AND_PROVENANCE.md), `PROVENANCE.json`, `AGGREGATE_TEST_REPORT.json`.

## Reproducibility Boundaries and Limitations

1. **Historical audit (`M02`, Protocols `P0`/`P1`/`P2`):** `src/digital_4739767_m02/` provides the exact metric and paired-inference implementations used for the historical audit, but full end-to-end re-execution of `P0`/`P1`/`P2` requires the original saved v1 recommendation lists and historical prepared artifacts (`results/ijecs_final_corrected/...`), which are private historical run outputs not redistributed here.
2. **Dataset access:** Users must download `train_ver2.csv` directly from Kaggle under Santander's competition terms.
3. **Synthetic policy parameters:** Age boundaries, expected margins, contact costs, and priorities in `configs/product_catalog_metadata_template.csv` are researcher-defined abstract heuristics, not measured bank economics or regulatory suitability rules.
4. **Sequential GRU GPU dependency:** Full PyTorch GRU training requires a PyTorch installation (`torch==2.11.0+cu128` on ENSET). Local CPU verification without PyTorch can use `--gru-backend numpy_reference` for synthetic smoke checks, which is not equivalent to the ENSET GPU GRU training run.
5. **Manuscript figures:** fixed publication PNG/SVG assets are provided; the script regenerates F3–F5 from aggregate inputs.
6. **Historical authorization:** the original preflight and corrective replay require archived private comparison artifacts, including original B01 outputs. A fresh Kaggle download alone cannot execute that exact forensic replay. The M06 training gate requires a genuinely validated Linux/CUDA readiness receipt. No historical receipt is redistributed or fabricated. See the full guide for scope.
