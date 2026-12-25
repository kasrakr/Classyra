# Development Roadmap

Each phase is a working vertical slice and starts only when its prompt is given.

| Phase | Slice | Exit criteria |
|---|---|---|
| 0 | Blueprint (these documents) | Reviewed by the owner |
| 1 | Foundation: scaffold, config, SQLite + Alembic, security middleware, task runner + SSE, app shell, tokens, themes | A no-op test task runs, reports, cancels and survives refresh |
| 2 | Import and explore tabular, image, text; Mercury uploader; versions and fingerprints | Three modalities import safely and preview |
| 3 | Fashionpedia: setup, import, instances, crops | Imports from the inbox with IDs preserved; honest empty state |
| 4 | Statistics, task definition, splits, preprocessing | Leakage tests pass, including grouped Fashionpedia splits |
| 5 | Classical ML, Experiment Management, runs, artifacts | Train, cancel, re-run for three modalities |
| 6 | Evaluation and comparison | Binary, multiclass, multilabel metrics with N/A rules |
| 7 | Deep learning for three modalities | Runs share the same experiment and evaluation paths |
| 8 | Prediction Studio and reports | Single and batch prediction with export |
| 9 | Hardening and first release | Acceptance matrix green; setup guide verified on a clean machine |

Experiment tracking arrives with the first training phase, not after it.

## Acceptance matrix
Test IDs are planned, not written.

| ID | Phase | Backend module | Screen | Verification |
|---|---|---|---|---|
| MH-01 | 1 | `main`, `config`, `db` | Shell, Settings | `test_health`, `test_loopback_default`, shell render test |
| MH-02 | 2 | `data_io.tabular` | Dataset Import | `test_import_csv_parquet`, `test_reject_malformed` |
| MH-03 | 2 | `data_io.image` | Dataset Import | `test_import_image_folder`, `test_import_manifest` |
| MH-04 | 2 | `data_io.text` | Dataset Import | `test_import_text_encodings` |
| MH-05 | 3 | `data_io.fashionpedia` | Fashionpedia setup | `test_ids_preserved`, `test_bbox_and_mask_crops`, `test_setup_states` |
| MH-06 | 2 | `data_io.fingerprint` | Explorer | `test_fingerprint_stable_and_sensitive` |
| MH-07 | 2, 4 | `services.analysis` | Explorer | `test_statistics_against_fixture` |
| MH-08 | 4 | `domain.tasks` | Task & split | `test_task_validation` (3 types) |
| MH-09 | 4 | `domain.splits` | Task & split | `test_split_seeded`, `test_groups_disjoint` |
| MH-10 | 4 | `ml.preprocessing` | Prepare | `test_fit_uses_train_only` |
| MH-11 | 4, 5 | `ml.preprocessing`, `ml.training` | Prepare | `test_resample_train_only` |
| MH-12 | 5 | `ml.sklearn_models` | Model, Train | `test_train_classical[modality,task]` |
| MH-13 | 7 | `ml.torch_models` | Model, Train | `test_train_deep[modality,task]` |
| MH-14 | 1 | `tasks` | Train, Overview | `test_cancel`, `test_restart_marks_interrupted`, `test_sse_resume` |
| MH-15 | 5 | `services.experiments` | Experiments | `test_run_snapshot_immutable`, `test_rerun_lineage` |
| MH-16 | 6 | `ml.metrics` | Evaluate | `test_metrics_na`, `test_threshold_tuned_on_val` |
| MH-17 | 6 | `services.compare` | Comparison | `test_incompatible_runs_flagged` |
| MH-18 | 8 | `services.prediction` | Prediction Studio | `test_predict_matches_training_pipeline`, e2e export |
| MH-19 | 1, 2 | `storage`, `data_io.archive_safety`, `api` | Dataset Import | `test_zip_slip`, `test_size_limits`, `test_bad_origin_rejected` |
| MH-20 | 1, 9 | — | All | axe checks, keyboard e2e, reduced-motion test |
