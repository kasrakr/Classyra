# Classyra user guide

Setup is in the [README](../README.md#-getting-started).

## Importing data
Open **Datasets > Import dataset**. A dataset appears in the catalog only after it has been validated
and registered.

| Source | Accepted | Notes |
|---|---|---|
| Tabular | `.csv`, `.xlsx`, `.parquet` | One file. The old `.xls` format is not supported |
| Text | `.csv`, `.json`, `.jsonl` | Choose the text column(s) and label column(s) |
| Images | `.zip`, or a folder | One folder per class (optional `train`/`val`/`test` above them), or images with a `manifest.csv` |
| Fashionpedia | Official files | Read from the inbox folder, not uploaded |
| Synthetic | Generated | Always marked as synthetic |

Fashionpedia setup, licensing and every import rule are in [docs/DATASETS.md](DATASETS.md).

### Where imports are stored
| Path under `data/` | Holds |
|---|---|
| `imports/{id}/` | Unfinished imports; removed on registration or discard |
| `datasets/{dataset}/{version}/` | Tables: `source/`, `data.parquet`. Images: `images/`. Fashionpedia: `segmentations.jsonl`, `ontology.json` |
| `datasets/{dataset}/{version}/previews/` | Thumbnails and crops, made when first viewed |
| `inbox/fashionpedia/` | Your Fashionpedia downloads; Classyra never deletes them |

In the catalog, **Delete metadata** keeps the files; **Delete local files** removes Classyra's copy.
Both ask you to type the dataset name.

## Statistics, splits and preprocessing
Open a dataset, then use the tabs above it.

- **Statistics:** descriptions, histograms, fitting and goodness-of-fit tests for your columns, and an
  explorer for 16 theoretical distributions. Once a split exists, the training part is shown by default.
  A test that does not apply says why instead of giving a number. A p-value is not proof.
- **Split:** random, stratified, group or predefined; optional cross-validation folds. Fashionpedia
  instances from one source image always stay together.
- **Preprocessing:** switch steps on, fit on the training part and compare before and after. Save the
  configuration to reuse it. Exclude identifier columns; the preview warns about likely ones.

## Training a model
Open **Model Studio** from the **Train** tab of a dataset. It needs a saved split.

1. Pick the dataset and split, then the preprocessing, the classifier and its parameters.
2. Choose how to handle class imbalance, and optionally cross-validation or a small parameter search
   (at most 60 candidates).
3. **Review this run** shows the row and feature counts and refuses combinations that cannot work.
   Then start it. You can cancel while it runs.

A run fits on the training part only and reports validation scores. The test part is scored only when you
press **Evaluate on the test set**; the saved model is reloaded and checked first, and each evaluation is
counted. Choosing between runs by their test scores makes those scores optimistic.

| Data | What the classifier sees |
|---|---|
| Tables | The columns after your preprocessing steps |
| Text | Count or TF-IDF features |
| Images and Fashionpedia crops | HOG and color histograms (default), either one alone, or 32×32 pixels |

XGBoost and LightGBM are installed with the backend. On macOS they also need OpenMP
(`brew install libomp`). LightGBM asks for 20 rows per leaf by default, so lower that on very small data.
SVM is limited to 20,000 training rows. Augmentation adds one changed copy of each training image.

Saved models are under `artifacts/runs/{run}/model.joblib`. They depend on the library versions that
made them, and opening a model file can run code, so only open files you trust. Deleting an experiment
deletes its model files.

Neural network runs save `best.pt`, `last.pt` and `preprocessor.joblib` in the same run folder. The weights are
loaded with PyTorch's `weights_only` mode after a SHA-256 check; the `.joblib` file carries the warning above.

## Training a neural network
Open **Training > New neural network run**. It needs a saved split.

| Data | Architectures |
|---|---|
| Tables | Configurable multi-layer perceptron |
| Text | TextCNN, bidirectional LSTM, with embeddings learned from scratch |
| Images and Fashionpedia crops | Small CNN trained from random weights; ResNet-18 and MobileNetV3-Small |

Choose the optimizer, epochs, batch size, learning rate, schedule, class weighting, early stopping, device and
seed. **Review this run** builds the network, pushes a small batch through it and shows its size. The
**Training Center** then shows state, epoch, step, loss, the chosen metric, device, elapsed time and the log.

- A run keeps the best and last checkpoints. Best is chosen on the validation part; without one, the last
  epoch is kept and early stopping is off.
- As for classical models, the test part is scored only when you ask.
- Fashionpedia: choose the main category (one of many) or the attributes (any number) as the split's target.
  Instances of one source image stay in one part, and this is checked again before training. Instances with no
  recorded attribute are left out of attribute training and scoring, for classical models too.
- Deep runs have no cross-validation or parameter search. The image size starts at 128 pixels.

**Install size.** PyTorch is a required dependency and is large (several GB on Linux, much less on Windows).

**GPU.** For an NVIDIA GPU (driver reporting CUDA 13.2 or higher), install the backend with
`-c constraints-gpu.txt`. The device list shows CUDA only when PyTorch can really use it. Classical models run
on the CPU. Mixed precision has not been tested.

**Pretrained weights** are never downloaded. ResNet-18 and MobileNetV3 offer them only if the official
torchvision file is already in your PyTorch cache (`torch.hub.get_dir()` followed by `checkpoints`).

**Reproducibility.** The run records the seed, preprocessing state, dataset fingerprint, configuration,
library versions and device. The same seed on another device or library version can give different numbers.

## Evaluating, comparing and predicting
**Evaluation workspace** (link on a finished run): metrics, confusion matrix, per-class or per-label results,
ROC, precision-recall and calibration curves, score distributions, and the rows the model got wrong.

- A metric that is undefined shows N/A and the reason. Precision of a class that was never predicted is
  undefined, so the macro precision is too.
- Thresholds (binary and multilabel) are the model's default or tuned for F1 on the validation rows. You can
  set one by hand on validation rows only. Test rows never choose anything.
- **Model** tab: permutation importance (tables), learning curve (classical models), loss curves (networks).
- Runs made before phase 6 have no per-row results: open the run and use **Score again**. Scoring the test part
  again is counted, as before.

**Compare runs** shows 2 to 8 runs side by side. Best values are marked only when dataset, target, classes,
split and scored rows are the same; otherwise the screen says what differs.

**Predict** runs a saved model and its own preprocessing on typed values, a CSV (up to 5,000 rows) or images
(up to 100). Export is CSV or JSON. Scores are not calibrated probabilities; the screen shows the calibration
error when it has been measured. Each batch is kept in `artifacts/runs/{run}/batches/`, **including its input
values or text**, until you delete the experiment.

## Explanations, ONNX and the queue
**Explanations** are asked for one input at a time, in **Predict** (after a prediction) and in the **Errors** tab of
the evaluation workspace.

- **Grad-CAM** (Small CNN, ResNet-18, MobileNetV3) shows which areas raised a class score. The map is as coarse
  as the last convolution stage. Classical image models have no such stage.
- **SHAP values** (table and text models) say how much each column or word raised or lowered the score, compared
  with 40 training rows (tables) or an empty text. Up to 11 inputs they are exact; above that they are estimated
  from sampled orders. Texts over 60 words are explained in groups of neighbouring words. Tables are limited to
  200 columns. Neither method shows cause and effect, or that the model's reason is a good one.

**Export to ONNX** (evaluation workspace, **Model** tab) downloads `model.onnx`, `classyra.json` (inputs, classes,
preprocessing facts, check results) and `example.npz`. The export is refused unless ONNX Runtime reproduces the
saved model's scores on at least 99% of up to 200 rows, so the dataset must still be present.

- `input.holds_preprocessing` is true only for some all-numeric table models: those take the raw columns.
- Otherwise the file takes prepared numbers (encoded table features, text vector, token ids or pixels). For text
  and images `classyra.json` describes how to make them; for tables it does not give enough to rebuild the
  preprocessing outside Classyra.
- Some combinations, such as a multilabel wrapper around a model the converter does not know, are refused with
  the reason.

**Queue** (Overview, Training, and the page of a queued run): a waiting task with higher priority starts first,
then the one that has waited longest. Priority does not stop a task that is already running.
`CLASSYRA_MAX_CONCURRENT_TASKS` sets how many run at once.

## Experiments and reports
An **experiment** groups runs of one dataset and one split, with an objective. A **run** is one execution.

- **Experiments** opens the run ledger: search, filter by state, task, modality, dataset, model, date or a
  metric, and sort. In the list, arrows or J/K move, Space selects, Enter opens and C compares.
- A run page shows notes, provenance, parameters, log, charts and files. A file is offered only if it is on
  disk, and served only if its SHA-256 still matches.
- **Pin as baseline** (one per dataset version and target) makes the comparison show differences to that run,
  only for runs with the same data, target, classes, split and scored rows.
- **Check re-run** lists what blocks a repeat and what changed in the environment. A repeat is always a new
  run. Table and text files are compared by hash; image folders only by file count and total size;
  Fashionpedia images in the inbox are not re-checked.
- **Make HTML and PDF report** saves both under `reports/{run}/`. The HTML needs no network. The PDF draws
  Western European and Persian/Arabic text; other scripts may not print (the HTML keeps them).
- **Resume from checkpoint** (under "Check resume or re-run") continues a cancelled, failed or interrupted
  deep run at the epoch after the last one saved, as a new run with the same settings.
- **Export experiment** / **Import experiment** move records, logs, the split and stored predictions between
  installations. No dataset or model files are included: import the same dataset first. An imported run can be
  read, compared, reported and trained again, but not used to predict.

## Changing the API or the database
- API: `python export_openapi.py` in `backend`, then `npm run gen:api` in `frontend`.
  A backend test fails when the schema file is out of date.
- Database: edit `classyra/db/models.py`, then in `backend` run
  `alembic revision --autogenerate -m "what changed"` and review the new file.

## Where things are
| Folder | Holds | In Git |
|---|---|---|
| `backend/` | FastAPI, SQLite models and migrations, task runner | yes |
| `frontend/` | React, TypeScript, Vite, Tailwind | yes |
| `docs/` | Documentation and screenshots | yes |
| `data/` | Database, datasets, imports, inbox, logs | no |
| `artifacts/`, `reports/` | Saved models, checkpoints, logs, charts and reports | no |

## Safety
The API listens on `127.0.0.1` only and has no login. It checks `Host` and `Origin`, and
writes need an `X-Classyra-Client` header. Do not expose it to a network.
