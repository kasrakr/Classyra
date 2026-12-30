# Development Roadmap

Each phase is a working vertical slice and starts only when its prompt is given.

| Phase | Slice | Exit criteria |
|---|---|---|
| 0 | Blueprint (these documents) | Reviewed by the owner |
| 1 | Foundation: scaffold, config, SQLite + Alembic, security middleware, task runner + SSE, app shell, tokens, themes | A no-op test task runs, reports, cancels and survives refresh |
| 2 | Import and explore tabular, image, text and Fashionpedia; synthetic data; Mercury uploader; versions and fingerprints | All sources import safely and preview; Fashionpedia IDs preserved |
| 3 | Statistical analysis, task definition, splits, leakage-safe preprocessing | Leakage tests pass, including grouped Fashionpedia splits |
| 4 | Classical ML, Experiment Management, runs, artifacts | Train, cancel, re-run for three modalities |
| 5 | Deep learning for three modalities | Runs share the same experiment and evaluation paths |
| 6 | Evaluation, comparison and Prediction Studio | N/A rules; single and batch prediction with export |
| 7 | Reports | Exportable reports |
| 8 | Hardening and first release | Acceptance report written; setup guide verified on a clean machine |

Fashionpedia import moved into phase 2; it still needs a check against the real download.

Experiment tracking arrives with the first training phase, not after it.

Phases 1 to 8 have been carried out. Phases 5 and 6 swapped places when the phase 5 prompt asked for deep
learning. Prediction Studio moved from phase 7 into phase 6. The open items are in
[ACCEPTANCE_REPORT.md](ACCEPTANCE_REPORT.md): a setup check on Windows, a run on the real Fashionpedia download
and the requirements marked partial below.

## Acceptance matrix
Tests are in `backend/tests/` unless marked. "UI" means `frontend/src/test/`; "smoke" means `backend/smoke.py`.

| ID | State | Where | Checked by |
|---|---|---|---|
| MH-01 | Met | `main`, `config`, `db` | `test_health`, `test_loopback_default`, UI, smoke |
| MH-02 | Met | `data_io.tabular` | `test_tabular_import_to_catalog`, `test_parquet_keeps_integers_lists_and_gaps` |
| MH-03 | Met | `data_io.images` | `test_image_zip_and_folder`, `test_archive_safety`, `test_manifest.py` |
| MH-04 | Met | `data_io.tabular` | `test_jsonl_json_and_errors`, `test_text_multilabel_and_xlsx` |
| MH-05 | Met on fixtures; real download not tried | `data_io.fashionpedia` | `test_fashionpedia`, `test_masks`, smoke |
| MH-06 | Met | `data_io.files` | `test_fingerprint_is_stable_and_sensitive` |
| MH-07 | Met | `analysis`, `services.frames` | `test_tabular_statistics_come_from_training_rows_only` |
| MH-08 | Met | `ml.problem` | `test_compatibility_is_explained_before_a_run_exists`, `test_mapping_single_multilabel_and_invalid` |
| MH-09 | Met | `services.splits`, `prep.splits` | `test_stratified_split_keeps_proportions_and_is_seeded`, `test_groups_are_never_divided` |
| MH-10 | Met | `prep` | `test_text_vocabulary_comes_from_training_rows_only`, `test_image_normalization_uses_training_images_only` |
| MH-11 | Met | `ml.problem` | `test_losses_match_the_task_and_weights_come_from_training_counts` (resampling of training rows has no test of its own) |
| MH-12 | Met | `services.training`, `ml.registry` | `test_training.py`, smoke |
| MH-13 | Met on CPU; GPU not tried | `dl` | `test_deep.py`, smoke |
| MH-14 | Met | `tasks` | `test_tasks.py`, UI, smoke |
| MH-15 | Met | `services.tracking`, `services.rerun` | `test_experiments.py` |
| MH-16 | Met | `ml.metrics`, `services.evaluation` | `test_evaluation.py`, UI |
| MH-17 | Met | `api.v1.evaluation`, `services.evaluation` | `test_comparison_says_when_runs_are_not_comparable` |
| MH-18 | Met | `services.prediction` | `test_binary_run_from_evaluation_to_exported_prediction`, smoke |
| MH-19 | Met | `data_io.files`, `middleware`, `storage` | `test_archive_safety`, `test_unsafe_paths_refused`, `test_bad_origin_host_and_missing_header_rejected`, `test_upload_rules` |
| MH-20 | Met for the checks run | frontend | UI keyboard tests; axe and reduced-motion checks were run by hand and are not part of the repository |
