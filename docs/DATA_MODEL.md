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
| `datasets` | name, modality (`tabular|image|text`), source (`upload|inbox|fashionpedia|demo`), description, archived_at |
| `dataset_versions` | dataset_id, number, state (`importing|ready|failed`), fingerprint, manifest_path, schema_json, sample_count, size_bytes, license_note, created_at |
| `samples` | version_id, index, rel_path or row_key, group_key, source_split, meta_json |
| `fashionpedia_instances` | sample_id (PK/FK), source_split, image_id, annotation_id, category_id, bbox_json, segmentation_ref, iscrowd, image_license_id, original_url |
| `label_fields` | version_id, name, kind (`single|multi`), origin |
| `label_classes` | field_id, external_id, name, supercategory, support |
| `sample_labels` | sample_id, class_id |

Fashionpedia attribute IDs are the `external_id` of the classes joined through `sample_labels`. Annotation IDs are unique per `(version, source_split, annotation_id)`. Tabular cell values stay in Parquet; `samples` indexes them.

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

## Tasks and artifacts
| Table | Key columns |
|-------|-------------|
| `tasks` | kind, state, stage, current, total, unit, cancel_requested, worker_pid, heartbeat_at, payload_json, result_ref, error_json, created/started/finished_at |
| `task_events` | task_id, seq, type, data_json, created_at (PK: task_id, seq) |
| `artifacts` | owner_type, owner_id, kind (`model|preprocessor|checkpoint|report|chart|log|predictions|manifest`), rel_path, sha256, size_bytes, media_type, created_at |

## Fingerprint
SHA-256 over a canonical, sorted manifest of `(relative path, size, content SHA-256)` plus annotation-file hashes and label schema. A changed file or label schema produces a new version. Versions in use by an experiment cannot be edited.

## Deletion
Datasets and experiments are archived by default. Permanent deletion is refused while dependents exist, then removes rows and files together.
