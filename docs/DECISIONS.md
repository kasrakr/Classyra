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
| D9 | Instances without attributes excluded from multilabel training | Absence is not proven | Proposed |
| D10 | Never load user-supplied serialized models | Loading them can execute code | Proposed |
| D11 | Host/Origin checks plus a required custom header | CORS alone does not stop requests to localhost | Proposed |
| D12 | Plotly.js (`plotly.js-dist-min`, lazy-loaded, own wrapper) | Zoom, hover, image export; size is acceptable locally | Proposed |
| D13 | TanStack Query for server state | Caching and task refresh | Proposed |
| D14 | Vermilion as the single signal color in both themes; cool neutrals; process rail instead of a sidebar | Distinct identity within the brief | Proposed |
| D15 | Self-hosted fonts | Works offline | Proposed |
| D16 | Exact dependency versions chosen and locked in Phase 1 | Nothing is installed yet | Open |

## Open questions
None blocks Phase 1. See:
1. **Target machine.** Operating system, RAM and GPU are unknown. They decide the PyTorch build, default limits and how large a Fashionpedia run is practical. Needed by Phase 1.
2. **Fashionpedia defaults (D8, D9) and category set** (parts excluded). Confirm before Phase 3.
3. **Text language.** Is Persian text needed? It affects tokenization and UI text direction. Confirm before Phase 2.

The Global Master Prompt is the governing brief and is not stored in this repository.
