# Decisions

Status "Proposed" means the owner has not confirmed it.

| # | Decision | Reason | Status |
|---|---|---|---|
| D1 | One FastAPI process plus spawned worker processes; no broker | Local, cross-platform, can force-stop a blocking `fit` | Proposed |
| D2 | One heavy task at a time by default | Avoids RAM/GPU contention | Proposed |
| D3 | SSE backed by a `task_events` table | One-way updates, resumable after refresh | Proposed |
| D4 | SQLAlchemy + Alembic, SQLite WAL | Migrations from day one | Proposed |
| D5 | Parquet for tabular data and manifests; SQLite for metadata and sample index | Typed, fast, small database | Proposed |
| D6 | Raw-body upload sessions | Enforce size while streaming; real byte progress | Proposed |
| D7 | Fashionpedia files come from a local inbox folder | Multi-GB archives should not pass through the browser | Proposed |
| D8 | Official validation annotations = test set; official train split by image into train/val | Comparable, leakage-safe | Proposed |
| D9 | Instances without attributes are excluded from multilabel training and scoring, for both engines | Absence is not proven | Done in Phase 5, not yet confirmed |
| D10 | Never load user-supplied serialized models | Loading them can execute code | Proposed |
| D11 | Host/Origin checks plus a required custom header | CORS alone does not stop requests to localhost | Proposed |
| D12 | Plotly.js (`plotly.js-basic-dist-min`, lazy-loaded, own wrapper) | Zoom, hover, image export; the basic build has every chart used so far at a quarter of the size | Done in Phase 3 |
| D13 | TanStack Query for server state | Caching and task refresh | Proposed |
| D14 | Vermilion as the single signal color in both themes; cool neutrals; process rail instead of a sidebar | Distinct identity within the brief | Proposed |
| D15 | Self-hosted fonts | Works offline | Proposed |
| D16 | Versions locked in `frontend/package-lock.json` and `backend/constraints.txt`; TypeScript held at 5.9 | `openapi-typescript` supports TypeScript 5 | Done in Phase 1 |
| D17 | Test-task endpoint `POST /tasks/test` | Exercises the task path before any import or training exists | Proposed |
| D18 | Workers exit if the API process dies and ignore Ctrl+C | A stopped backend must record `interrupted`, never leave a task running | Proposed |
| D19 | No Persian text for now: text is treated as left-to-right English | Owner's answer before Phase 2 | Confirmed |
| D20 | Fashionpedia import moved from Phase 3 into Phase 2 | Phase 2 prompt; owner chose to build all of it | Confirmed |
| D21 | Parquet is an import format beside CSV and `.xlsx`; `.xls` is not supported | Spec asked for Parquet; no reliable `.xls` reader chosen | Confirmed (Parquet), Proposed (`.xls`) |
| D22 | A fingerprint depends on content and label configuration, not file names | Renaming a file does not change the data; registering the same data twice warns | Proposed |
| D23 | Fashionpedia images are read in place from the inbox | Avoids a second multi-GB copy | Proposed |
| D24 | Preprocessing steps run in a fixed order; steps can be switched off but not reordered | The order is the statistically sound one; free reordering invites leakage and nonsense | Proposed |
| D25 | KS and Anderson-Darling with estimated parameters use a parametric bootstrap (199 samples, at most 2,000 values) | The textbook null distribution does not apply | Proposed |
| D26 | Previews fit on at most 20,000 training rows and say so; test values are never shown | Keeps the screen quick without touching held-out data | Proposed |
| D27 | Predefined Fashionpedia split: official validation is the test set, validation is carved from training; random splitting is refused | Instances of one image must not cross parts | Proposed |
| D28 | Statistics, splits and previews answer directly rather than as background tasks | Fast at the sizes tested; revisit for the full Fashionpedia download | Proposed |
| D29 | Fit on the training part only, also for the final model; validation is never merged in | Keeps validation scores meaningful for the saved model | Proposed |
| D30 | Test scoring is a separate, counted action on the reloaded model | The test part cannot leak into a choice unnoticed | Proposed |
| D31 | Parameter search compares on folds or validation, at most 60 candidates | Bounded compute; never selects on test | Proposed |
| D32 | Imbalance handling is chosen per run and replaces the preprocessing configuration's imbalance step | One visible place for it | Proposed |
| D33 | Model files are SHA-256 checked before loading; only files Classyra wrote are loaded | Loading a joblib file can execute code (see D10) | Proposed |
| D34 | Forests use threads; search runs in one worker process | Workers cannot start child processes | Proposed |
| D35 | Early stopping is off for gradient boosting and the perceptron | Their internal validation split ignores groups | Proposed |
| D36 | Images reach classical models as HOG/color descriptors or small pixel grids; SVM stops at 20,000 rows; feature matrices stop at 3 GB | Keeps runs meaningful and within memory | Proposed |
| D37 | Run metrics are stored as JSON on the run | Simple until comparison needs querying | Proposed |
| D38 | XGBoost and LightGBM are required dependencies | Owner asked that they are not optional | Confirmed |
| D39 | PyTorch and torchvision are required dependencies, imported only when needed | Deep learning is core; the API still starts quickly | Proposed |
| D40 | Deep and classical runs share the run, experiment, test-evaluation and cancel paths | One record and one set of rules for the test part | Proposed |
| D41 | Pretrained weights are used only if already cached; nothing is downloaded | Local-first; no silent network access | Proposed |
| D42 | Binary uses one output with BCEWithLogitsLoss, multiclass cross-entropy, multilabel BCEWithLogitsLoss | Matches what each task means | Proposed |
| D43 | No cross-validation or parameter search for deep runs | Cost; a validation part is used instead | Proposed |
| D44 | Data loading stays in the training process | Workers cannot start child processes (see D34) | Proposed |
| D45 | Per-row results of validation and test are stored as `.npz`, loaded without pickle | Curves, errors and thresholds come from the real run | Proposed |
| D46 | Tuned thresholds maximize F1 on validation rows; hand-set ones are refused on test rows | The test part cannot choose anything | Proposed |
| D47 | Undefined metrics are N/A, including macro precision when a class is never predicted | Phase 6 prompt: no silent zeros | Proposed |
| D48 | Runs are ranked only when dataset, target, classes, split and scored rows match | Otherwise the numbers answer different questions | Proposed |
| D49 | Predictions run in the API process, in bounded batches | Short jobs; no task needed | Proposed |
| D50 | Calibration is measured, not corrected | No score is presented as calibrated | Proposed |
| D51 | Each run stores a provenance snapshot (dataset, version, split, row identities, file identity) | History must not change when names or the model registry do | Proposed |
| D52 | One baseline per dataset version and target; deltas only against directly comparable runs | A difference between unlike measurements misleads | Proposed |
| D53 | Reports are made with ReportLab; HTML and PDF come from the same content and charts | One new dependency, works offline | Proposed |
| D54 | A re-run with a changed environment needs explicit acceptance and is always a new run | No silent claim of reproducibility | Proposed |
| D55 | New work is refused when free disk space falls below `CLASSYRA_MIN_FREE_BYTES` (500 MB) | A readable refusal is better than a half-written run | Proposed |

## Open questions
None blocks current work. See:
1. **Target machine.** The operating system is Windows. RAM and GPU are unknown. They decide the PyTorch build, default limits and how large a Fashionpedia run is practical. Needed before a large image run.
2. **Fashionpedia split defaults (D8, D9).** Parts are excluded unless chosen at import. Confirm D8 and D9 before training on the real download.

The Global Master Prompt is the governing brief and is not stored in this repository.
