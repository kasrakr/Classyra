# Data Model

IDs are UUID strings unless noted. Timestamps are UTC. JSON columns are validated by Pydantic before writing. Large content lives on disk.

## Relationships
```
datasets 1─n dataset_versions 1─n samples 1─n sample_labels n─1 label_classes n─1 label_fields
dataset_versions 1─n split_sets 1─n split_assignments
dataset_versions 1─n experiments n─1 split_sets
experiments 1─n experiment_runs 1─n run_metrics / artifacts / evaluations
experiment_runs n─1 model_versions n─1 model_definitions
tasks 1─n task_events
```

## Data
| Table | Key columns |
|-------|-------------|
| `datasets` | name, modality (`tabular|image|text`), source (`upload|fashionpedia|synthetic`), description, archived_at |
| `dataset_versions` | dataset_id, number, state (`ready|files_removed`), fingerprint, storage_path, sample_count, size_bytes, license_note, config_json, summary_json, warnings_json, created_at |
| `samples` | version_id, index, rel_path or row_key, group_key, source_split, meta_json |
| `fashionpedia_instances` | sample_id (PK/FK), source_split, image_id, annotation_id, category_id, bbox_json, segmentation_ref, iscrowd, image_license_id, original_url |
| `label_fields` | version_id, name, kind (`single|multi`), origin |
| `label_classes` | field_id, external_id, name, supercategory, support |
| `sample_labels` | sample_id, class_id |

Fashionpedia attribute IDs are the `external_id` of the classes joined through `sample_labels`. Annotation IDs are unique per `(version, source_split, annotation_id)`. Tabular cell values stay in Parquet; `samples` indexes them.

Phase 3 adds:

| Table | Key columns |
|-------|-------------|
| `split_sets` | dataset_id, name, config_json (field, strategy, ratios, seed, group column, folds), summary_json, fingerprint of the data split, created_at |
| `split_assignments` | split_set_id, sample_id, part (`train|val|test`), fold |
| `preprocessing_configs` | name (unique), modality, ordered steps with parameters, updated_at |

Deleting a split removes its assignments. A configuration stores settings only; fitted transformers will be saved with each trained model.

## Experiments
| Table | Key columns |
|-------|-------------|
| `split_sets` | version_id, task_json, strategy, seed, ratios_json, group_column, fingerprint |
| `split_assignments` | split_set_id, sample_id, part (`train|val|test|excluded`), reason |
| `model_definitions` | key (unique), family, modalities_json, task_types_json |
| `model_versions` | definition_id, version, param_schema_json, code_fingerprint |
| `experiments` | name, question, version_id, split_set_id, task_json, default_config_json, tags_json, archived_at |
| `experiment_runs` | experiment_id, number, parent_run_id, model_version_id, state, task_id, config_json, preprocessing_json, seed, env_json, dataset_fingerprint, started_at, finished_at, error_json, test_evaluation_count |
| `run_metrics` | run_id, part, name, label_class_id (nullable), step (nullable), value (nullable), na_reason |
| `evaluations` | run_id, part, thresholds_json, threshold_source, state, report_artifact_id |
| `prediction_jobs` | run_id, task_id, input_artifact_id, output_artifact_id, row_count |

**Experiment vs run.** An experiment is a question asked of one dataset version, task definition and split (for example "which tabular model handles this imbalance best?"). A run is one execution with a frozen full configuration. Editing experiment defaults never changes past runs. A re-run creates a new run with `parent_run_id`.

**Comparability.** Runs are directly comparable when dataset fingerprint, task definition and split fingerprint match. Otherwise the comparison screen says which differ and does not rank them.

`env_json`: Python and library versions, OS, CPU, RAM, GPU/CUDA/MPS where available, determinism flags, Classyra version and Git commit.

**As built in phase 4.** `experiments` also has `split_set_id`. `experiment_runs` also has `model_key`,
`model_version`, `dataset_fingerprint`, `split_fingerprint`, `summary_json`, `warnings_json`, `env_json`,
`metrics_json`, `test_json`, `test_evaluation_count`, `evaluation_task_id` and `error_json`. Metrics are kept
in `metrics_json` and `test_json`; the `run_metrics` and `evaluations` tables above are not used yet. The model
registry lives in code (`ml/registry.py`), and each run records the model key and version. A split used by an
experiment cannot be deleted.

**Added in phase 5.** No new tables or migration. A deep run has three `artifacts` rows (`model`,
`checkpoint`, `preprocessor`), its history and timing in `metrics_json`, its label mapping in `summary_json`, and
`task_events` of type `metric` (`kind` = `phase`, `step` or `epoch`) for live telemetry.

**Added in phase 6.** No new tables. Artifact kinds `predictions_val` and `predictions_test` hold per-row
results. Importance and learning curves are keys of `metrics_json`. Prediction batches are JSON files under the
run's artifact folder. The `evaluations` and `prediction_jobs` tables above were not needed.

## Tasks and artifacts
| Table | Key columns |
|-------|-------------|
| `tasks` | kind, state, stage, current, total, unit, cancel_requested, worker_pid, heartbeat_at, payload_json, result_ref, error_json, created/started/finished_at |
| `task_events` | task_id, seq, type, data_json, created_at (PK: task_id, seq) |
| `artifacts` | owner_type, owner_id, kind (`model|preprocessor|checkpoint|report|chart|log|predictions|manifest`), rel_path, sha256, size_bytes, media_type, created_at |

## Fingerprint
SHA-256 over a canonical, sorted manifest of `(relative path, size, content SHA-256)` plus annotation-file hashes and label schema. A changed file or label schema produces a new version. Versions in use by an experiment cannot be edited.

## Deletion
Phase 2 datasets can have their metadata deleted (files stay) or their local files deleted (metadata stays), each
after typing the dataset name. Refusing deletion while experiments depend on a dataset arrives with experiments.

**Added in phase 7** (migration 0005). `experiment_runs`: `name`, `notes`, `is_baseline`, `provenance_json`.
`experiments`: `intent_json` (the objective is `question`). New artifact kinds: `log`, `chart_data`,
`chart_<id>`, `report_html`, `report_pdf`; classical runs also get `preprocessor`. Report paths are relative
to the report root, all others to the artifact root.
