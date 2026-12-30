# Classyra — Product Specification

Status: written as the phase 0 blueprint and kept as the statement of intent. What is built, what differs and what is missing is listed in [ACCEPTANCE_REPORT.md](ACCEPTANCE_REPORT.md).

## 1. Goal
A local-first workbench for classification: import a dataset, understand it, define the task and split, preprocess, train classical or deep models, evaluate, compare experiments, predict and export. Every result is traceable to the data, configuration, code and environment that produced it.

## 2. Target user
One person on their own computer: a student, ML practitioner or researcher who knows basic ML vocabulary and wants rigorous experiments without writing the plumbing each time. No accounts, roles or collaboration.

## 3. Core workflow
Import → inspect/validate → define task and split → preprocess → configure model → train → evaluate → save/compare → predict/export.

Each step produces a stored, versioned object (dataset version, task definition, split set, preprocessing config, run, evaluation, prediction job). A later step only accepts finished objects from the earlier ones.

## 4. Core user workflows
| ID | Workflow | Done when |
|----|----------|-----------|
| W1 | Import a dataset | A validated, immutable dataset version exists, or a readable error explains why not |
| W2 | Explore it | Schema, class/label distribution, missing values and samples are visible, computed from the data |
| W3 | Define task and split | Target(s), task type, grouping and a frozen split are saved |
| W4 | Train | A run finishes, fails or is cancelled with its state persisted |
| W5 | Evaluate | Task-valid metrics exist; undefined ones show N/A with a reason |
| W6 | Compare and re-run | Runs are side by side with configuration differences; any run can be re-run from its snapshot |
| W7 | Predict | A finished model scores new input with the same preprocessing; results export |

## 5. Scope
**Modalities:** Tabular (CSV, Parquet), Image (class-folder archive, image archive + manifest CSV, Fashionpedia), Text (CSV, JSONL).

**Tasks:** Binary, Multiclass, Multilabel classification.

**Model families:** both are required.

| Modality | Classical ML (scikit-learn) | Deep learning (PyTorch) |
|----------|-----------------------------|-------------------------|
| Tabular | Dummy baseline, logistic regression, linear SVM, random forest, histogram gradient boosting | MLP |
| Text | TF-IDF + logistic regression / linear SVM / naive Bayes | Small 1D-CNN or embedding-bag classifier |
| Image | Hand-crafted features (colour histogram, HOG-style) + linear model / random forest | Small CNN; torchvision backbones with optional local pretrained weights |

Multilabel classical models use one-vs-rest where the estimator needs it. A dummy baseline is always offered so results have a floor.

## 6. Out of scope
Cloud deployment, Docker, PostgreSQL, GitHub Actions, hosted inference, mandatory external AI APIs, authentication, multi-tenancy, collaboration, public SaaS. Object detection and segmentation as trainable tasks. HumanStyleNet features (styling, outfit scoring, recommendation).

## 7. Local operating model
- Backend binds to `127.0.0.1`. The frontend is the only intended client.
- SQLite for metadata; the local filesystem for data and artifacts.
- No network calls during normal import, training or prediction. Downloads (dependencies, datasets, pretrained weights) happen only when the user starts them.
- Uploaded files are data. Classyra never executes them and never loads a user-supplied serialized model (pickle, joblib, `.pt`).

## 8. Fashionpedia
Fashionpedia is a featured, first-class dataset in the catalog with its own setup workflow. In Classyra it is an **image classification** use case; detection and segmentation are not task types.

- **Sample:** one annotation instance, rendered as a bounding-box crop (configurable padding). Optional mask-aware crop fills pixels outside the instance mask.
- **Multiclass target:** the main apparel category (27 per the official description). Apparel parts (19) are excluded by default and can be included explicitly. Which category IDs are main apparel is read from the annotation file and verified in the Fashionpedia phase, not hard-coded.
- **Multilabel targets:** fine-grained attributes (294 per the official description), with a configurable minimum-support filter.
- **Instances with no attributes** are excluded from attribute training by default, because an empty list does not prove that every attribute is absent. The count excluded is shown.
- **`iscrowd` instances** are excluded by default.
- **Splits:** grouped by original image. Default: the official annotated validation set is the held-out test set; the official training set is split by image into train and validation. The official test images have no published annotations in these files and are not used for metrics.
- **Preserved:** image ID, annotation ID, category ID, attribute IDs, bbox, segmentation, image license ID and original URL where present.
- **Storage:** local only, never in Git.
- **Honest setup state:** until files are imported there are no preview rows or statistics, only instructions.

### Acquisition
The user downloads from the links in the official repository, <https://github.com/cvdfoundation/fashionpedia>: `train2020.zip`, `val_test2020.zip`, `instances_attributes_train2020.json`, `instances_attributes_val2020.json`, and places them in `data/inbox/fashionpedia/`.

### Terms
Per <https://fashionpedia.github.io/home/data_license.html>: annotations, ontology and website are CC BY 4.0. Fashionpedia does **not** own the image copyrights; image use must follow the terms of the source sites (Flickr, Unsplash, Burst, Freestocks, Kaboompics, Pexels), and users accept responsibility. Classyra shows this before import and does not bundle or redistribute images.

## 9. Requirements
### Must-have (first usable release)
| ID | Requirement |
|----|-------------|
| MH-01 | Local app: loopback API, React UI, SQLite, filesystem artifacts |
| MH-02 | Import tabular datasets with validation |
| MH-03 | Import image datasets (class folders, manifest) safely |
| MH-04 | Import text datasets |
| MH-05 | Fashionpedia setup, import and instance samples with preserved IDs |
| MH-06 | Immutable dataset versions with fingerprints |
| MH-07 | Dataset explorer: preview, schema, distributions, missing values |
| MH-08 | Binary, multiclass and multilabel task definition |
| MH-09 | Seeded stratified and group-aware splits, saved and reusable |
| MH-10 | Leakage-safe preprocessing: imputation, encoding, scaling, image transforms/augmentation, text vectorization/tokenization |
| MH-11 | Class imbalance handling (class weights, train-only resampling) |
| MH-12 | Classical ML training for all three modalities |
| MH-13 | Deep learning training for all three modalities |
| MH-14 | Background jobs with truthful progress, cancellation and recovery |
| MH-15 | Experiment Management: experiments, runs, snapshots, re-run |
| MH-16 | Task-valid evaluation including multilabel thresholds; N/A handling |
| MH-17 | Compare runs |
| MH-18 | Prediction on single and batch input, with export |
| MH-19 | Upload, path and file safety controls |
| MH-20 | Light and dark themes, keyboard access, reduced motion |

### Important follow-ups
Feature selection tools; cross-validation; hyperparameter search (grid/random); HTML report export; chart export to PNG/SVG/CSV; dataset and experiment deletion with storage accounting; experiment export/import; probability calibration; checkpoint resume.

### Advanced / optional
Grad-CAM style explanations; permutation and SHAP-style importance; architecture plugin folder for user code (explicitly trusted); ONNX export; scheduled run queue with priorities; optional in-app dataset downloader.

## 10. Quality rules
- Never show invented data, progress or results. Demo data is labelled "Demo".
- The test set is never used for model selection or threshold tuning.
- A seed improves repeatability; it does not guarantee bit-identical results across hardware or library versions.
