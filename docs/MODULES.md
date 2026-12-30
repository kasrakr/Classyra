# Modules

## Backend (`backend/classyra`)
| Module | Holds |
|---|---|
| `api/v1` | Routes: `system`, `tasks`, `imports`, `datasets`, `analysis`, `experiments` (runs), `evaluation`, `observatory` (history, reports, re-run) |
| `schemas` | Request and response shapes; the OpenAPI file is generated from them |
| `services` | Use cases: datasets, staging, splits, preprocessing, training, deep, inference, evaluation, prediction, tracking, history, charts, reports, rerun |
| `data_io` | Importers and validators for each source |
| `analysis` | Column statistics, distributions, fitting, goodness of fit |
| `prep` | Splits and preprocessing, fitted on training rows only |
| `ml` | Classical model registry, features, metrics, curves, per-row results, model files |
| `dl` | Network registry, data loading, trainer, checkpoints |
| `tasks` | Queue, worker processes, cancellation, recovery |
| `db`, `repositories` | SQLAlchemy models, Alembic migrations, queries |
| `storage.py` | Disk-space checks and plain messages for resource failures |

## Frontend (`frontend/src`)
| Folder | Holds |
|---|---|
| `app` | Providers, router, navigation |
| `api` | The one typed client, generated types, task events |
| `features/*` | One folder per area: overview, datasets, analysis, preprocessing, training, deep, experiments, evaluation, prediction, reports, settings, tasks |
| `components` | UI primitives, shell, charts |
| `styles` | Design tokens |

## Adding a model
Classical: add an entry in `ml/registry.py`. Network: write a `torch.nn.Module` and register an `Architecture`
in `dl/registry.py` (its docstring is the reference). Forms and checks follow from the entry.

## Third-party interface code
The only component adapted from 21st.dev is the Mercury uploader (`components/ui/mercury-upload.tsx`). It
shows transfer progress that was actually measured, falls back to a plain surface without WebGL, stops its
motion when reduced motion is requested, and plays no sound.
