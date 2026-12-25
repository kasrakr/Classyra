# API Contract

Base path `/api/v1`. JSON unless noted. Phase numbers refer to `DEVELOPMENT_ROADMAP.md`. Nothing is implemented yet.

## Conventions
- Errors: `application/problem+json`: `{type,title,status,detail,code,fields?}`.
- Lists: `Page[T] = {items: T[], total: int, limit: int, offset: int}`.
- State-changing requests need `X-Classyra-Client`; creations accept `Idempotency-Key`.
- Long work returns `202` with a `TaskRef`.

## Endpoints
| Method and path | Request → Response | Owner | Phase |
|---|---|---|---|
| GET `/health` | → `Health` | api | 1 |
| GET `/settings` | → `SettingsView` | settings | 1 |
| GET `/tasks`, `/tasks/{id}` | → `Page[Task]`, `Task` | tasks | 1 |
| GET `/tasks/{id}/events` | SSE `TaskEvent` | tasks | 1 |
| POST `/tasks/{id}/cancel` | → `Task` | tasks | 1 |
| POST `/imports` | `ImportCreate` → `ImportSession` | datasets | 2 |
| PUT `/imports/{id}/files/{file_id}` | raw bytes → `UploadedFile` | datasets | 2 |
| POST `/imports/{id}/commit` | `ImportOptions` → `TaskRef` | datasets | 2 |
| DELETE `/imports/{id}` | → `204` | datasets | 2 |
| GET `/datasets`, `/datasets/{id}` | → `Page[DatasetSummary]`, `DatasetDetail` | datasets | 2 |
| GET `/dataset-versions/{id}/preview` | → `Page[SamplePreview]` | datasets | 2 |
| GET `/dataset-versions/{id}/samples/{sid}/image` | → image | datasets | 2 |
| GET `/fashionpedia/status` | → `FashionpediaStatus` | fashionpedia | 3 |
| POST `/fashionpedia/imports` | `FashionpediaImport` → `TaskRef` | fashionpedia | 3 |
| POST `/dataset-versions/{id}/statistics` | `StatsRequest` → `TaskRef` | analysis | 4 |
| GET `/dataset-versions/{id}/statistics` | → `Statistics` | analysis | 4 |
| POST `/split-sets` | `SplitCreate` → `SplitSet` | splits | 4 |
| POST `/preprocessing/preview` | `PreprocessPreview` → `PreviewResult` (train part only) | preprocessing | 4 |
| GET `/models` | `?modality&task` → `ModelInfo[]` | registry | 5 |
| POST `/experiments` | `ExperimentCreate` → `Experiment` | experiments | 5 |
| GET `/experiments`, `/experiments/{id}` | → `Page[Experiment]`, `ExperimentDetail` | experiments | 5 |
| POST `/experiments/{id}/runs` | `RunCreate` → `RunAccepted` | training | 5 |
| GET `/runs/{id}` | → `Run` | experiments | 5 |
| POST `/runs/{id}/cancel` | → `Run` | training | 5 |
| POST `/runs/{id}/rerun` | `RerunOptions` → `RunAccepted` | training | 5 |
| POST `/runs/compare` | `{run_ids: 2..8}` → `Comparison` | experiments | 6 |
| POST `/runs/{id}/evaluations` | `EvaluationCreate` → `TaskRef` | evaluation | 6 |
| GET `/evaluations/{id}` | → `Evaluation` | evaluation | 6 |
| POST `/runs/{id}/predict` | `PredictInput` → `PredictionResult` (single) | prediction | 8 |
| POST `/runs/{id}/prediction-jobs` | `BatchPredict` → `TaskRef` | prediction | 8 |
| GET `/prediction-jobs/{id}/download` | → file | prediction | 8 |
| POST `/reports` | `ReportCreate` → `TaskRef` | reports | 8 |
| GET `/artifacts/{id}/download` | → file | storage | 5 |

## Core types (Pydantic, abbreviated)
```python
Modality  = Literal["tabular", "image", "text"]
TaskType  = Literal["binary", "multiclass", "multilabel"]
TaskState = Literal["queued","running","cancelling","succeeded","failed","cancelled","interrupted"]

class Health(BaseModel):
    status: Literal["ok","degraded"]; version: str; database: bool; data_dir_writable: bool; device: str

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
    name: str; modality: Modality
    format: Literal["csv","parquet","jsonl","image_folder_zip","image_manifest_zip"]
    files: list[FileDecl]                    # name, size_bytes

class ImportSession(BaseModel):
    id: UUID; files: list[UploadSlot]; max_bytes: int; expires_at: datetime

class DatasetSummary(BaseModel):
    id: UUID; name: str; modality: Modality; latest_version_id: UUID | None
    sample_count: int | None; state: str; is_demo: bool

class DatasetDetail(DatasetSummary):
    versions: list[DatasetVersion]; columns: list[ColumnInfo]; label_fields: list[LabelField]; license_note: str | None

class FashionpediaStatus(BaseModel):
    state: Literal["not_downloaded","partial","ready_to_import","importing","imported","invalid"]
    found: list[str]; missing: list[str]; inbox_path: str; problems: list[str]

class TaskDefinition(BaseModel):
    task_type: TaskType; target: str; positive_class: str | None = None

class SplitCreate(BaseModel):
    version_id: UUID; task: TaskDefinition
    strategy: Literal["random","stratified","group","stratified_group","predefined"]
    ratios: tuple[float,float,float]; group_column: str | None = None; seed: int

class RunCreate(BaseModel):
    model_key: str; model_version: str; params: dict; preprocessing: PreprocessingConfig
    imbalance: Literal["none","class_weight","oversample","undersample"]; seed: int

class RunAccepted(BaseModel):
    run_id: UUID; task_id: UUID

class MetricValue(BaseModel):
    name: str; value: float | None; na_reason: str | None; label: str | None; part: Literal["train","val","test"]

class Comparison(BaseModel):
    comparable: bool; mismatches: list[str]; runs: list[Run]; config_diff: list[DiffRow]; metrics: list[MetricRow]

class EvaluationCreate(BaseModel):
    part: Literal["val","test"]; thresholds: Literal["default","tune_on_validation"]

class PredictInput(BaseModel):
    values: dict | None = None; text: str | None = None; upload_id: UUID | None = None   # exactly one

class PredictionResult(BaseModel):
    labels: list[str]; scores: list[LabelScore] | None; score_kind: Literal["probability","decision"] | None
```
