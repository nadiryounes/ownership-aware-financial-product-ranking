# DIGITAL-4739767 — Critères d'acceptation de la mission 05 sur ENSET (M04D-02)

Ce document définit les conditions cumulatives exigées par `validate_mission_05_receipt()` (`src/digital_4739767_m4/orchestrator.py`) avant le déverrouillage de tout entraînement scientifique Santander en mission 06.

## 1. Principe de séparation des vérifications

Un contrôle isolé du GPU (`verify_enset_environment.py --kind gpu`) produit un rapport marqué `receipt_type = "environment_gpu_check_only"` et `authorizes_scientific_training = false`. Ce fichier ne peut pas débloquer `--mode scientific-training`, même si `--unlock-scientific-training` est passé en ligne de commande.

Le déverrouillage exige un reçu consolidé (`receipt_type = "mission_05_consolidated_acceptance"`), produit sur ENSET par `scripts/consolidate_mission_05_receipt.py` après exécution réussie de toutes les étapes de la mission 05 et validation humaine explicite. Aucun reçu Mission 05 n'est fabriqué en mission 04E.

## 2. Champs obligatoires vérifiés automatiquement par le code

| Bloc du reçu consolidé | Critère de validation bloquant |
| :--- | :--- |
| En-tête | `receipt_type == "mission_05_consolidated_acceptance"`, `mission_id == "05"`, `overall_status == "PASS"` |
| `pipeline_identity` | `version == "0.4.5-04e"` et `pipeline_sha256` (64 hex) égal au `compute_pipeline_code_sha256()` du code exécuté |
| `validated_config` | `search_plan_sha256` égal au SHA-256 canonique du `HYPERPARAMETER_SEARCH_PLAN.json` chargé ; `protocol_sha256` valide (64 hex) |
| `environment_validation` | `status == "PASS"`, `platform == "Linux"`, `python` commençant par `"3.12"`, environnements isolés (`.venv` préexistant intact) |
| `cuda_validation` | `status == "PASS"`, `cuda_equivalence == "PASS"`, `neighbors_max_abs_diff <= 1e-12`, `als_score_max_abs_diff <= 1e-5` (TF32 désactivé pendant le gate) |
| `mandatory_tests` | `status == "PASS"`, `failed == 0`, `passed >= 51` (tous les tests existants + tests résiduels 04E réussis dans `.venv-revision-gpu`) |
| `smoke_tests` | `status == "PASS"`, `dry_run == "PASS"`, `synthetic_e2e == "PASS"` |
| `benchmarks_validation` | `status == "PASS"`, `scales_completed` incluant `large_cpu` (`25 000`) et `representative_enset` (`100 000`–`200 000`), `cuda_executed == true` |
| `human_authorization` | `approved == true`, `approver_name` non vide, `approved_at_utc` horodaté, `approval_scope == "mission_06_santander_scientific_training"` |

## 3. Calibration des ressources avant la mission 06 (M04D-07)

Les mesures réelles produites par `ENSET_M05_BENCHMARKS.json` et `ENSET_M05_ENV_GPU.json` (RAM hôte, limite cgroup v1/v2, VRAM NVIDIA A10, espace disque libre, pics RSS par étape et débit de `build_hprr_feature_frame`) servent à fixer :

1. le plafond `--max-memory-mib` (ou le maintien de `auto` à `85 %` de la limite cgroup/hôte détectée) ;
2. `--max-cached-bundles` (défaut `4`) et `max_aux_cache_entries` (défaut `16`) ;
3. le choix du mode de graines des ablations et politiques (`primary_3_seeds` pour les tableaux principaux du manuscrit, `exploratory_single_seed` uniquement pour des essais exploratoires étiquetés comme tels).

Aucune consommation mémoire ni durée d'exécution ENSET n'est estimée ou inventée avant l'exécution réelle de la mission 05.
