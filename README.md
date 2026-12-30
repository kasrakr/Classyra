<a id="readme-top"></a>

<img src="docs/banner.svg" alt="Classyra banner" width="100%"/>

<div align="center">

# Classyra

[![Typing SVG](https://readme-typing-svg.demolab.com/?font=Fira+Code&weight=600&size=28&duration=3000&pause=900&color=C2411C&center=true&vCenter=true&width=750&height=60&lines=Classical+ML+and+PyTorch%2C+on+your+own+computer;Every+run+recorded.+Every+score+explained.;No+cloud.+No+account.+No+telemetry.)](https://github.com/kasrakr/Classyra)

A local machine learning workbench for classification: bring a table, text or images, and get an evaluated model with the record of how you got there. Built with FastAPI, React, scikit-learn and PyTorch.

<p>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=white" alt="React 19" />
  <img src="https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/github/license/kasrakr/Classyra?style=for-the-badge&color=3B82F6" alt="License" />
</p>
<p>
  <img src="https://img.shields.io/github/last-commit/kasrakr/Classyra?style=for-the-badge&color=2563EB" alt="Last commit" />
  <img src="https://img.shields.io/github/repo-size/kasrakr/Classyra?style=for-the-badge&color=2563EB" alt="Repo size" />
  <img src="https://img.shields.io/github/stars/kasrakr/Classyra?style=for-the-badge&color=facc15" alt="Stars" />
</p>

<img src="https://visitor-badge.laobi.icu/badge?page_id=kasrakr.Classyra" alt="Visitors" />

</div>

## 📖 Table of Contents

- [About the Project](#-about-the-project)
- [Preview](#-preview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 🧭 About the Project

**Classyra** takes a classification problem from files on your disk to a reproducible model. It runs entirely on your computer.

It is deliberately strict where it is easy to fool yourself:

- you say what the target is, and the data is split **before** anything is fitted,
- the test rows are never used to choose anything,
- every run records its data, split, settings, seed and library versions,
- a metric that is undefined shows **N/A and the reason**, not a zero.

**Fashionpedia** is a first-class dataset: Classyra turns its annotations into garment crops, keeps all garments from one photograph in the same split part, and supports category and attribute classification. The dataset is not bundled; download it from its publisher ([setup and licence](docs/DATASETS.md#fashionpedia)). The acceptance workflow has been checked with Fashionpedia-format fixtures only; the real download has not yet been validated.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 📸 Preview

<div align="center">
  <img src="docs/screenshots/overview.png" alt="Classyra overview" width="1100" />
</div>

| Evaluation |
|---|
| ![Evaluation workspace](docs/screenshots/evaluation.png) |

<details>
<summary><b>➕ More views (click to expand)</b></summary>
<br>

<table>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/experiments.png" alt="Experiment ledger: every run, searchable" width="100%" /><br/>
<sub>Experiment ledger: every run, searchable</sub>
</td>
</tr>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/compare.png" alt="Comparing runs, with a dummy baseline as the floor" width="100%" /><br/>
<sub>Comparing runs, with a dummy baseline as the floor</sub>
</td>
</tr>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/statistics.png" alt="Column statistics from the training rows" width="100%" /><br/>
<sub>Column statistics from the training rows</sub>
</td>
</tr>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/studio.png" alt="Model Studio: set up a run" width="100%" /><br/>
<sub>Model Studio: set up a run</sub>
</td>
</tr>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/run-record.png" alt="Run record: notes, log and test results" width="100%" /><br/>
<sub>Run record: notes, log and test results</sub>
</td>
</tr>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/predict.png" alt="Prediction Studio" width="100%" /><br/>
<sub>Prediction Studio</sub>
</td>
</tr>
<tr>
<td align="center" width="100%">
<img src="docs/screenshots/training-center-dark.png" alt="Training Center for neural networks (dark theme)" width="100%" /><br/>
<sub>Training Center for neural networks (dark theme)</sub>
</td>
</tr>
</table>

</details>

<sub>All screenshots use generated demo data, so the scores say nothing about model quality on real problems.</sub>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## ✨ Features

|     | Feature | Description |
|:---:|---|---|
| 📥 | **Import** | CSV, XLSX, Parquet, JSON and JSONL; image folders or ZIP, with or without a manifest; Fashionpedia; generated data, always marked as such. |
| 📊 | **Statistics** | Column summaries, distribution fitting, goodness-of-fit tests and 16 theoretical distributions. |
| 🧹 | **Leakage-safe preparation** | Random, stratified, group or predefined splits; preprocessing fitted on training rows only. |
| 🧠 | **Classical ML** | scikit-learn, XGBoost and LightGBM classifiers, plus a dummy baseline. |
| 🔥 | **Deep learning** | PyTorch MLP, TextCNN, BiLSTM, small CNN, ResNet-18 and MobileNetV3. CPU training is covered by the acceptance tests; the NVIDIA GPU path has not yet been acceptance-tested. |
| ⏯️ | **Live training** | Stream epoch, step and loss updates; cancel a run; resume deep-learning runs from the last completed epoch. |
| 🎯 | **Evaluation** | Confusion matrix, ROC, precision-recall, calibration diagnostics, thresholds and an error browser. Probability calibration is measured and displayed, but is not applied to model outputs. |
| 🗂️ | **Experiment tracking** | Automatic run ledger, baselines, fair comparison, re-run check, export and import. |
| 🔮 | **Prediction Studio** | Predict from typed values, CSV or images with the model's own preprocessing. |
| 📄 | **Reports** | HTML and PDF run reports; charts download as SVG, PNG or CSV. PDF text support covers Western European and Persian/Arabic scripts; use HTML reports for other scripts. |

### Planned / not yet implemented

- Grad-CAM and SHAP explanations.
- ONNX model export.
- Priority-based run scheduling.
- Plugin folder and dataset downloader.

The implementation status and known limitations are tracked in the [acceptance report](docs/ACCEPTANCE_REPORT.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🧱 Tech Stack

<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/SQLite-07405E?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=white" alt="React" />
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite" />
  <img src="https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" />
</div>

```mermaid
flowchart LR
    UI["Browser: React, TypeScript, Vite"] -- "HTTP /api/v1" --> API["FastAPI on 127.0.0.1"]
    API -- "server-sent events" --> UI
    API --> DB[("SQLite: metadata, tasks, events")]
    API --> FS[("data/ artifacts/ reports/")]
    API -- "task manager spawns" --> W["Worker process: import, train, evaluate"]
    W --> DB
    W --> FS
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 📁 Project Structure

```text
Classyra/
├── backend/
│   ├── classyra/           # FastAPI app
│   │   ├── api/            # HTTP routes
│   │   ├── services/       # Splits, training, evaluation, reports, export
│   │   ├── ml/  dl/        # Classical and PyTorch engines
│   │   ├── data_io/        # Safe importers
│   │   └── tasks/          # Background worker processes
│   ├── tests/
│   └── smoke.py            # End-to-end check against a real server
├── frontend/src/           # React app: components and features
├── docs/                   # Guides, design notes, screenshots
├── data/                   # Database and datasets (generated, not in Git)
└── artifacts/  reports/    # Models and reports (generated, not in Git)
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🚀 Getting Started

### Prerequisites

- Python 3.12 or newer
- Node.js 22.12 or newer
- Optional: an NVIDIA GPU. For a CUDA-enabled PyTorch installation, follow the version-specific instructions in [Troubleshooting](docs/TROUBLESHOOTING.md). GPU execution has not yet been covered by the acceptance tests.

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/kasrakr/Classyra.git
cd Classyra
```

```powershell
# 2. Backend, http://127.0.0.1:8000 (Windows PowerShell, terminal 1)
cd backend
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]" -c constraints.txt   # GPU: -c constraints-gpu.txt
.venv\Scripts\python -m classyra

# 3. Frontend, http://127.0.0.1:5173 (terminal 2, from the repository folder)
cd frontend
npm ci
npm run dev
```

On macOS or Linux use `python3 -m venv .venv` and `.venv/bin/python`. macOS also needs OpenMP (`brew install libomp`).

Then open **http://127.0.0.1:5173** 🎉

### Check it

```powershell
cd backend
.venv\Scripts\python -m pytest     # backend tests
.venv\Scripts\python smoke.py      # end-to-end workflows
cd ..\frontend
npm test
npm run build
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🧭 Usage

1. **Datasets → Import dataset** (or generate synthetic data).
2. Open the dataset, look at its **Statistics**, then create a **Split**.
3. Set up **Preprocessing** and train from **Model Studio**, or from **Training** for a neural network.
4. Open the **Evaluation workspace**, and score the test part once you have chosen your model.
5. Compare runs in **Experiments**, make a report, or predict in **Prediction Studio**.

The full walkthrough is in the [User Guide](docs/USER_GUIDE.md).

| More documentation | About |
|---|---|
| [Datasets](docs/DATASETS.md) | Import rules, Fashionpedia setup and licence |
| [Experiment tracking](docs/EXPERIMENT_TRACKING.md) | What is recorded, comparison, re-run, reports |
| [Architecture](docs/ARCHITECTURE.md) · [API](docs/API_CONTRACT.md) · [Data model](docs/DATA_MODEL.md) | Design |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | When something goes wrong |
| [Acceptance report](docs/ACCEPTANCE_REPORT.md) | What was verified, and what was not |

> **Note:** the API listens on `127.0.0.1` and has no login. Do not expose it to a network. Only open model files you trust.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🚧 Roadmap

- [x] Tabular, text and image import, including Fashionpedia-format data
- [x] Classical ML and PyTorch training with experiment tracking
- [x] Evaluation, comparison, Prediction Studio and HTML/PDF reports
- [x] Deep-learning checkpoint resume and experiment export/import
- [ ] Grad-CAM and SHAP explanations
- [ ] ONNX model export
- [ ] Priority-based run scheduling
- [ ] Plugin folder and dataset downloader

### Partial work and validation still pending

- Storage accounting records dataset sizes, but there is no storage overview yet.
- Probability calibration diagnostics are displayed, but calibration is not applied.
- The real Fashionpedia download and NVIDIA GPU execution have not been tested in acceptance testing.
- Windows setup and end-to-end verification remain to be completed.

See the [acceptance report](docs/ACCEPTANCE_REPORT.md) for test results, caveats and known limitations, and the [development roadmap](docs/DEVELOPMENT_ROADMAP.md) for the requirement-by-requirement status.

See the [issues page](https://github.com/kasrakr/Classyra/issues) for open items.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🤝 Contributing

Feedback and pull requests are welcome.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m "Add AmazingFeature"`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](./LICENSE) for details.
The bundled Vazirmatn font is under the [SIL Open Font License](backend/classyra/fonts/OFL.txt).

## 📬 Contact

**Kasra Karimian**

<div align="center">
  <a href="https://github.com/kasrakr">
    <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" />
  </a>
  <a href="https://linkedin.com/in/kasrakarimian">
    <img src="https://img.shields.io/badge/LinkedIn-A855F7?style=for-the-badge&logo=linkedin&logoColor=white&labelColor=1E1B4B" alt="LinkedIn" />
  </a>
  <a href="https://t.me/lowkasra">
    <img src="https://img.shields.io/badge/Telegram-8B5CF6?style=for-the-badge&logo=telegram&logoColor=white&labelColor=1E1B4B" alt="Telegram" />
  </a>
  <a href="mailto:kasrakarimaian84@gmail.com">
    <img src="https://img.shields.io/badge/Email-6D28D9?style=for-the-badge&logo=gmail&logoColor=white&labelColor=1E1B4B" alt="Email" />
  </a>
</div>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<details>
<summary>⭐ Star History</summary>
<img src="https://api.star-history.com/svg?repos=kasrakr/Classyra&type=Date" alt="Star history" width="100%" />
</details>

<div align="center">

If this project helped you, consider giving it a ⭐. It means a lot to me!

</div>

<img src="https://capsule-render.vercel.app/api?type=waving&height=160&color=0:C2411C,100:14181C&section=footer&animation=fadeIn" alt="" width="100%"/>
