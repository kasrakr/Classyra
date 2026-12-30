# API Contract

Base path `/api/v1`. JSON unless noted. Phase numbers refer to `DEVELOPMENT_ROADMAP.md`. Only the phase 1 to 6 rows are implemented; `/api/v1/openapi.json` describes them exactly. `Idempotency-Key` is not implemented.

## Conventions
- Errors: `application/problem+json`: `{type,title,status,detail,code,fields?}`.
- Lists: `Page[T] = {items: T[], total: int, limit: int, offset: int}`.
- State-changing requests need `X-Classyra-Client`.
- Long work returns `202` with a `TaskRef`.

## Endpoints
| Method and path | Request → Response | Owner | Phase |
|---|---|---|---|
| GET `/health` | → `Health` | api | 1 |
| GET `/settings` | → `SettingsView` | settings | 1 |
| GET `/library/summary` | → `LibrarySummary` | system | 1 |
| POST `/tasks/test` | `TestTaskCreate` → `202 TaskRef` | tasks | 1 |
| GET `/tasks`, `/tasks/{id}` | → `Page[Task]`, `Task` | tasks | 1 |
| GET `/tasks/{id}/events` | SSE `TaskEvent` | tasks | 1 |
| POST `/tasks/{id}/cancel` | → `Task` | tasks | 1 |
| GET, POST `/imports` | `ImportCreate` → `ImportSession` | datasets | 2 |
| PUT `/imports/{id}/files/{file_id}` | raw bytes → `ImportFile` | datasets | 2 |
| POST `/imports/{id}/inspect` | `InspectRequest` → `202 TaskRef` | datasets | 2 |
| GET `/imports/{id}` | → `ImportDetail` (session and validation report) | datasets | 2 |
| POST `/imports/{id}/preview` | `PreviewRequest` → `PreviewResult` | datasets | 2 |
| GET `/imports/{id}/images/{index}` | → image | datasets | 2 |
| POST `/imports/{id}/register` | `RegisterRequest` → `202 TaskRef` (`result_ref` is the dataset ID) | datasets | 2 |
| DELETE `/imports/{id}` | → `204` | datasets | 2 |
| POST `/datasets/synthetic` | `SyntheticRequest` → `202 TaskRef` | datasets | 2 |
| GET `/datasets`, `/datasets/{id}` | → `Page[DatasetSummary]`, `DatasetDetail` | datasets | 2 |
| PATCH `/datasets/{id}` | name, description → `DatasetDetail` | datasets | 2 |
| DELETE `/datasets/{id}?confirm=<name>` | → `204` (metadata only) | datasets | 2 |
| DELETE `/datasets/{id}/files?confirm=<name>` | → `204` (Classyra's files only) | datasets | 2 |
| GET `/datasets/{id}/samples`, `/samples/{sid}` | → `Page[SampleRow]`, `SampleDetail` | datasets | 2 |
| GET `/datasets/{id}/samples/{sid}/image?variant=` | → `thumb`, `source`, `crop` or `mask` | datasets | 2 |
| GET `/fashionpedia/status` | → `FashionpediaStatus` | datasets | 2 |
| GET `/analysis/distributions` | → distribution catalog | analysis | 3 |
| POST `/analysis/distributions/{curves,interval,sample}` | family and parameters → PMF/PDF, CDF, moments; probability; sample | analysis | 3 |
| GET `/datasets/{id}/variables` | → columns with their kind | analysis | 3 |
| POST `/datasets/{id}/statistics` | `Rows` (column, split, part) → description, KDE, fittable families | analysis | 3 |
| POST `/datasets/{id}/fit` | `FitRequest` → estimated parameters, curve, Q-Q | analysis | 3 |
| POST `/datasets/{id}/gof` | `GofRequest` → test results; a test that does not apply carries the reason | analysis | 3 |
| GET, POST `/datasets/{id}/splits`; DELETE `/splits/{id}` | `SplitRequest` → saved split with per-part summary | analysis | 3 |
| GET `/preprocessing/steps/{modality}` | → step catalog | analysis | 3 |
| GET, PUT `/preprocessing/configs`; DELETE `/preprocessing/configs/{id}` | `ConfigRequest` → saved configuration | analysis | 3 |
| POST `/datasets/{id}/preprocessing/preview` | split and steps → fitted on training rows; before/after | analysis | 3 |
| GET `/models` | → `{models: ModelInfo[], representations}` | registry | 4 |
| POST `/runs/check` | `RunRequest` → resolved summary and warnings, or the reason it is refused | training | 4 |
| POST `/runs` | `RunRequest` → `202` run and task IDs; creates the experiment when none is given | training | 4 |
| GET `/runs/{id}` | → run: state, logs, configuration, metrics, test result, artifact | experiments | 4 |
| POST `/runs/{id}/evaluate` | → `202` task; scores the saved model on the test part and counts it | training | 4 |
| GET `/runs/{id}/model` | → the saved model file | storage | 4 |
| GET `/experiments`, `/experiments/{id}` | → list; experiment with its runs | experiments | 4 |
| DELETE `/experiments/{id}` | → `204`; also deletes its model files | experiments | 4 |
| GET `/deep/options` | → architectures, training defaults and the devices PyTorch can use | registry | 5 |
| GET `/runs?engine=deep\|classical` | → recent runs | experiments | 5 |
| GET `/runs/{id}/model?kind=model\|checkpoint\|best_checkpoint\|preprocessor` | → that saved file | storage | 5 |
| GET `/runs/{id}/evaluation?part=&thresholds=&threshold=` | → metrics, curves, distributions, context | evaluation | 6 |
| GET `/runs/{id}/errors` | filters and paging → rows with truth, prediction, scores | evaluation | 6 |
| POST `/runs/{id}/analyses` | `{what: predictions\|importance\|learning_curve}` → `202` task | evaluation | 6 |
| POST `/comparisons` | `{run_ids: 2..8, part}` → comparability, mismatches, metrics | evaluation | 6 |
| GET `/runs/{id}/prediction-schema` | → inputs the model needs, classes, calibration status | prediction | 6 |
| POST `/runs/{id}/predictions` | one of `rows`, `texts`, `csv`, `images` → predictions | prediction | 6 |
| GET `/runs/{id}/predictions/{pid}/download?format=csv\|json` | → file | prediction | 6 |
| POST `/reports` | `ReportCreate` → `TaskRef` | reports | 7 |

## Core types (Pydantic, abbreviated)
```python
Modality  = Literal["tabular", "image", "text"]
TaskType  = Literal["binary", "multiclass", "multilabel"]
TaskState = Literal["queued","running","cancelling","succeeded","failed","cancelled","interrupted"]

class Health(BaseModel):
    status: Literal["ok","degraded"]; version: str; database: bool; data_dir_writable: bool; worker: bool; device: str

class Progress(BaseModel):
    stage: str; current: int | None = None; total: int | None = None; unit: str | None = None

class Task(BaseModel):
    id: UUID; kind: str; state: TaskState; progress: Progress
    error: Problem | None; result_ref: str | None; created_at: datetime; finished_at: datetime | None

class TaskRef(BaseModel):
    task_id: UUID

class TaskEvent(BaseModel):
    seq: int; type: Literal["state","progress","metric","log"]; data: dict; at: datetime

class ImportCreate(BaseModel):
    modality: Literal["tabular", "text", "image", "fashionpedia"]; files: list[FileDecl]  # name, size_bytes

class ImportConfig(BaseModel):
    task_type: TaskType | None; target_columns: list[str]; text_columns: list[str]
    delimiter: str | None; include_parts: bool; include_crowd: bool

# Dataset and sample types: see /api/v1/openapi.json.

class TaskDefinition(BaseModel):
    task_type: TaskType; target: str; positive_class: str | None = None

class SplitCreate(BaseModel):
    version_id: UUID; task: TaskDefinition
    strategy: Literal["random","stratified","group","stratified_group","predefined"]
    ratios: tuple[float,float,float]; group_column: str | None = None; seed: int

# RunRequest: see /api/v1/openapi.json. Cancel a run with POST /tasks/{task_id}/cancel;
# run it again by posting a new RunRequest with parent_run_id.
# A model key starting with "dl_" is a PyTorch run; RunRequest.training holds its optimizer and schedule.
# GET /runs/{id} then adds engine, files and telemetry {epochs, steps (last 300), current}.

# Evaluation and prediction bodies: see schemas/evaluation.py and /api/v1/openapi.json.
```

## Phase 7, as built
| Method and path | Does |
|---|---|
| GET `/history` | Run ledger with filters, sorting and paging |
| PATCH `/runs/{id}`, PATCH `/experiments/{id}` | Name, notes, baseline; name, objective |
| GET `/runs/{id}/charts`, `/runs/{id}/artifacts[/{artifact_id}]` | Chart data; files, verified before serving |
| GET, POST `/runs/{id}/rerun` | Validate, then start a new run |
| POST `/runs/{id}/resume` | Continue an unfinished deep run from its checkpoint, as a new run |
| GET `/experiments/{id}/export`; POST `/experiments/import` | Download a ZIP of records; add one (raw ZIP body) |
| POST `/runs/{id}/reports`, GET `/reports` | Make and list reports (answers directly, not a task) |

`POST /comparisons` also takes `baseline_run_id`. The planned `POST /reports` was not built.

## Phase 8, as built
No endpoints were added. Two error codes were:

| Status | Code | When |
|---|---|---|
| 507 | `disk_full` | An import, run, re-run or report would start with too little free space, or a write ran out of space |
| 500 | `file_error` | Any other failure reading or writing a local file |
