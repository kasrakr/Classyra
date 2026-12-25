# Architecture

Status: proposed. No application code exists yet.

## 1. Overview
```
Browser (React + TS + Vite)
   │  HTTP /api/v1  (JSON, raw-body upload)   ▲ SSE events
   ▼                                          │
FastAPI (127.0.0.1)
   routes → services → domain → repositories ──► SQLite (metadata, tasks, events)
                 │                        └────► data/ (datasets, artifacts, logs)
                 └─ task manager ──spawns──► worker process (import / train / evaluate / predict)
                                               writes progress to SQLite, files to data/
```
One API process and short-lived worker processes. No message broker.

## 2. Boundaries
| Layer | Owns | Must not |
|-------|------|----------|
| `api` | Routing, Pydantic schemas, HTTP errors | Contain ML logic or SQL |
| `services` | Use cases, transactions, authorization of state changes | Know about HTTP |
| `domain` | Task types, split rules, metric rules, state machine | Import FastAPI or SQLAlchemy |
| `ml` | Model registry, preprocessing, training, evaluation | Write to the database directly |
| `data_io` | Importers, validators, fingerprinting | Trust file names or metadata |
| `repositories` | All SQLAlchemy queries | Hold business rules |
| `storage` | Path resolution, atomic writes, hashes | Accept absolute paths from requests |
| `tasks` | Queue, worker processes, events, cancellation | Block the event loop |

Workers call `ml` and pass results to a small reporter interface that persists them.

## 3. Folder structure
```
backend/
  pyproject.toml  alembic.ini
  classyra/
    main.py  config.py
    api/v1/{health,datasets,tasks,experiments,runs,evaluations,predictions,models,settings}.py
    schemas/  services/  domain/  repositories/
    db/{models.py,session.py,migrations/}
    data_io/{tabular,image,text,fashionpedia,archive_safety,fingerprint}.py
    ml/{registry.py,preprocessing/,sklearn_models/,torch_models/,metrics/,training/}
    tasks/{manager,worker,events,cancel}.py
    storage/
  tests/{unit,integration,fixtures}/
frontend/
  components.json
  src/
    app/{router,providers}
    api/{client,types.gen,events}.ts
    features/{overview,datasets,analysis,preprocessing,studio,experiments,evaluation,prediction,reports,settings}/
    components/ui/        # shadcn + adapted 21st.dev components (mercury-upload.tsx)
    components/charts/    # Plotly wrapper and theme
    styles/tokens.css
docs/
data/                     # git-ignored, location configurable
```

## 4. Configuration
`pydantic-settings`, prefix `CLASSYRA_`, with `.env.example`: `DATA_DIR`, `HOST` (default `127.0.0.1`), `PORT`, `ALLOWED_ORIGINS`, `MAX_UPLOAD_BYTES`, `MAX_ARCHIVE_EXPANDED_BYTES`, `MAX_ARCHIVE_FILES`, `MAX_IMAGE_PIXELS`, `MAX_CONCURRENT_TASKS` (default 1), `DEVICE` (`auto|cpu|cuda|mps`). No machine paths in code.

`data/` layout: `inbox/`, `datasets/{dataset_id}/{version_id}/`, `runs/{run_id}/`, `predictions/{job_id}/`, `tmp/`, `logs/`, `classyra.db`. `.gitignore` excludes `data/`, `*.db*`, checkpoints and build output.

## 5. Frontend ↔ backend
- One typed client. Types are generated from the FastAPI OpenAPI schema; a test fails if they drift.
- TanStack Query holds server state; URL holds view state (dataset, tab, selected runs).
- Upload uses `XMLHttpRequest` inside the client because it reports upload bytes.
- Errors use one envelope (`application/problem+json`).

## 6. Long-running tasks
**States:** `queued → running → succeeded | failed | cancelled`, plus `cancelling` and `interrupted`.

- The API writes a `tasks` row, then the manager starts a worker with the spawn method (same behaviour on Windows, macOS, Linux).
- The worker appends to `task_events` (monotonic `seq`): stage changes, counted progress (files, batches, epochs), metrics, log lines. Writes are throttled.
- `GET /tasks/{id}/events` streams those rows as SSE, resuming from `Last-Event-ID`.
- Progress is `current/total` only when the total is known. Otherwise the UI shows the named stage with an indeterminate indicator. An sklearn `fit` with no callbacks reports stages, not a percentage.

**Cancellation:** the API sets `cancel_requested`. The worker checks between files, batches and epochs. A blocking `fit` cannot be interrupted cooperatively, so after a grace period the manager terminates the worker process. Outputs are written to a temporary directory and renamed only on success, so a killed task leaves no artifact marked complete.

**Recovery after refresh:** the UI asks `GET /tasks?state=active`, then subscribes to each task's events.

**Recovery after backend restart:** `running` or `cancelling` tasks with no live worker (PID plus heartbeat) become `interrupted`; `queued` tasks are queued again. Interrupted training can be re-run; checkpoint resume is a follow-up.

## 7. SQLite concurrency
WAL mode, `foreign_keys=ON`, `busy_timeout`, short transactions. Each process opens its own engine. Alembic manages migrations from the first schema.

## 8. Model registry
Each model registers: `key`, `version`, family (`classical|deep`), modalities, task types, a Pydantic hyperparameter schema, capabilities (probabilities, progress, early stopping) and a factory. The UI builds its form from the schema, so adding an estimator or architecture does not change routes or screens.

## 9. Leakage controls
Order is fixed: split → fit preprocessing on train → transform validation/test. Resampling and augmentation apply to train only. Groups never cross splits. Thresholds are tuned on validation. Test metrics are computed by the evaluation step and never feed training, early stopping or ranking defaults.

## 10. Security
Loopback binding reduces exposure but a web page in the same browser can still send requests to localhost. Therefore:
- Allow only configured `Host` values (blocks DNS rebinding) and `Origin` values; CORS lists only the Vite origin.
- State-changing requests require the header `X-Classyra-Client`, which forces a CORS preflight.
- Archives: reject absolute paths, `..`, symlinks and devices; enforce file count, expanded size and compression ratio; extract under a generated directory.
- Check extension **and** content; decode images with a pixel limit.
- Storage paths are generated IDs, stored relative to `DATA_DIR`; user file names are metadata only.
- Load only artifacts Classyra wrote, after verifying their SHA-256; use `torch.load(weights_only=True)`.
- Neutralize spreadsheet formulas in CSV exports.

## 11. Testing
| Level | Tool | Focus |
|-------|------|-------|
| Domain / ML unit | Pytest | splits, leakage, metrics, fingerprints |
| API / integration | Pytest + HTTP client, temp data dir | contracts, task lifecycle, cancellation, restart |
| Security | Pytest | zip-slip, size limits, origin/host checks |
| Components | Vitest + Testing Library | forms, states, uploader |
| End to end | Playwright (local) | import → train → compare → predict |

Fixtures are tiny generated files, including a synthetic Fashionpedia-shaped JSON. No real Fashionpedia images in Git.
