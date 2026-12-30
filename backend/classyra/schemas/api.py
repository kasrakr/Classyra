from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from classyra.db import models
from classyra.domain.tasks import TaskState


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: bool
    data_dir_writable: bool
    worker: bool
    device: str


class Limits(BaseModel):
    max_upload_bytes: int
    max_archive_expanded_bytes: int
    max_archive_files: int
    max_image_pixels: int
    max_concurrent_tasks: int


class SettingsView(BaseModel):
    host: str
    port: int
    database_path: str
    dataset_root: str
    artifact_root: str
    report_root: str
    device: str
    limits: Limits


class LibrarySummary(BaseModel):
    datasets: int
    experiments: int
    runs: int


class Progress(BaseModel):
    stage: str
    current: int | None
    total: int | None
    unit: str | None


class TaskError(BaseModel):
    code: str
    detail: str


Priority = Literal["low", "normal", "high"]
PRIORITIES: dict[str, int] = {"low": -1, "normal": 0, "high": 1}


class Task(BaseModel):
    id: str
    kind: str
    state: TaskState
    priority: Priority
    progress: Progress
    error: TaskError | None
    result_ref: str | None
    created_at: datetime
    finished_at: datetime | None

    @classmethod
    def from_row(cls, row: models.Task) -> "Task":
        return cls(
            id=row.id,
            kind=row.kind,
            state=row.state,
            priority=next(name for name, value in PRIORITIES.items() if value == row.priority),
            progress=Progress(stage=row.stage, current=row.current, total=row.total, unit=row.unit),
            error=row.error_json,
            result_ref=row.result_ref,
            created_at=row.created_at,
            finished_at=row.finished_at,
        )


class QueueEntry(BaseModel):
    task: Task
    label: str | None
    run_id: str | None


class Queue(BaseModel):
    workers: int
    running: list[QueueEntry]
    queued: list[QueueEntry]


class PriorityUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    priority: Priority


class TestTaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: int = Field(20, ge=1, le=200)
    delay_ms: int = Field(250, ge=0, le=2000)
    fail_at: int | None = Field(None, ge=1)


class TaskRef(BaseModel):
    task_id: str
