#!/usr/bin/env python3
"""Bring Classyra's README feature claims in line with docs/ACCEPTANCE_REPORT.md.

Run this script from the root of a clean Classyra checkout:
    python fix_classyra_readme.py

Only README.md is changed. The script aborts without writing if the expected
source text is not present exactly once, so it will not silently overwrite a
README that has changed since this patch was prepared.
"""
from __future__ import annotations

from pathlib import Path
import sys

README = Path("README.md")

if not README.is_file():
    sys.exit("README.md was not found. Run this script from the Classyra repository root.")

text = README.read_text(encoding="utf-8")

replacements: list[tuple[str, str]] = [
    (
        "**Fashionpedia** is a first-class dataset: Classyra turns its annotations into garment crops, keeps all garments of one photograph in the same split part, and trains category and attribute classifiers. The dataset is not bundled; you download it from its publisher ([setup and licence](docs/DATASETS.md#fashionpedia)).",
        "**Fashionpedia** is a first-class dataset: Classyra turns its annotations into garment crops, keeps all garments from one photograph in the same split part, and supports category and attribute classification. The dataset is not bundled; download it from its publisher ([setup and licence](docs/DATASETS.md#fashionpedia)). The acceptance workflow has been checked with Fashionpedia-format fixtures only; the real download has not yet been validated.",
    ),
    (
        "| 🔥 | **Deep learning** | PyTorch MLP, TextCNN, BiLSTM, small CNN, ResNet-18 and MobileNetV3, on CPU or NVIDIA GPU. |\n"
        "| ⏯️ | **Live training** | Epoch, step and loss as they happen; cancel, and resume from a checkpoint. |\n"
        "| 🎯 | **Evaluation** | Confusion matrix, ROC, precision-recall, calibration, thresholds and an error browser. |\n"
        "| 🔍 | **Explanations** | Grad-CAM heatmaps for image networks; SHAP values for table rows and texts. |\n"
        "| 📤 | **ONNX export** | Download a model for use elsewhere, checked against the original before it is sent. |\n"
        "| 🚦 | **Run queue** | High, normal and low priority for waiting tasks. |\n"
        "| 🗂️ | **Experiment tracking** | Automatic run ledger, baselines, fair comparison, re-run check, export and import. |\n"
        "| 🔮 | **Prediction Studio** | Predict from typed values, CSV or images with the model's own preprocessing. |\n"
        "| 📄 | **Reports** | HTML and PDF run reports; charts download as SVG, PNG or CSV. |",
        "| 🔥 | **Deep learning** | PyTorch MLP, TextCNN, BiLSTM, small CNN, ResNet-18 and MobileNetV3. CPU training is covered by the acceptance tests; the NVIDIA GPU path has not yet been acceptance-tested. |\n"
        "| ⏯️ | **Live training** | Stream epoch, step and loss updates; cancel a run; resume deep-learning runs from the last completed epoch. |\n"
        "| 🎯 | **Evaluation** | Confusion matrix, ROC, precision-recall, calibration diagnostics, thresholds and an error browser. Probability calibration is measured and displayed, but is not applied to model outputs. |\n"
        "| 🗂️ | **Experiment tracking** | Automatic run ledger, baselines, fair comparison, re-run check, export and import. |\n"
        "| 🔮 | **Prediction Studio** | Predict from typed values, CSV or images with the model's own preprocessing. |\n"
        "| 📄 | **Reports** | HTML and PDF run reports; charts download as SVG, PNG or CSV. PDF text support covers Western European and Persian/Arabic scripts; use HTML reports for other scripts. |\n\n"
        "### Planned / not yet implemented\n\n"
        "- Grad-CAM and SHAP explanations.\n"
        "- ONNX model export.\n"
        "- Priority-based run scheduling.\n"
        "- Plugin folder and dataset downloader.\n\n"
        "The implementation status and known limitations are tracked in the [acceptance report](docs/ACCEPTANCE_REPORT.md).",
    ),
    (
        "- Optional: an NVIDIA GPU with a driver reporting CUDA 13.2 or higher",
        "- Optional: an NVIDIA GPU. For a CUDA-enabled PyTorch installation, follow the version-specific instructions in [Troubleshooting](docs/TROUBLESHOOTING.md). GPU execution has not yet been covered by the acceptance tests.",
    ),
    (
        "## 🚧 Roadmap\n\n"
        "- [x] Tabular, text and image import, including Fashionpedia\n"
        "- [x] Classical and PyTorch training with automatic experiment tracking\n"
        "- [x] Evaluation, comparison, prediction and reports\n"
        "- [x] Checkpoint resume and experiment export/import\n"
        "- [x] Grad-CAM and SHAP explanations\n"
        "- [x] ONNX export\n"
        "- [x] Run queue with priorities\n\n",
        "## 🚧 Roadmap\n\n"
        "- [x] Tabular, text and image import, including Fashionpedia-format data\n"
        "- [x] Classical ML and PyTorch training with experiment tracking\n"
        "- [x] Evaluation, comparison, Prediction Studio and HTML/PDF reports\n"
        "- [x] Deep-learning checkpoint resume and experiment export/import\n"
        "- [ ] Grad-CAM and SHAP explanations\n"
        "- [ ] ONNX model export\n"
        "- [ ] Priority-based run scheduling\n"
        "- [ ] Plugin folder and dataset downloader\n\n"
        "### Partial work and validation still pending\n\n"
        "- Storage accounting records dataset sizes, but there is no storage overview yet.\n"
        "- Probability calibration diagnostics are displayed, but calibration is not applied.\n"
        "- The real Fashionpedia download and NVIDIA GPU execution have not been tested in acceptance testing.\n"
        "- Windows setup and end-to-end verification remain to be completed.\n\n"
        "See the [acceptance report](docs/ACCEPTANCE_REPORT.md) for test results, caveats and known limitations, and the [development roadmap](docs/DEVELOPMENT_ROADMAP.md) for the requirement-by-requirement status.\n\n",
    ),
]

# Validate every source block before changing anything.
for old, _new in replacements:
    count = text.count(old)
    if count != 1:
        sys.exit(f"Expected one occurrence of a source block, found {count}. No files were changed.")

updated = text
for old, new in replacements:
    updated = updated.replace(old, new, 1)

backup = README.with_suffix(".md.bak")
if backup.exists():
    sys.exit(f"Refusing to overwrite existing backup: {backup}")
backup.write_text(text, encoding="utf-8")
README.write_text(updated, encoding="utf-8", newline="\n")

print("Updated README.md successfully.")
print(f"Original README saved as {backup}.")
print("Review with: git diff -- README.md")
