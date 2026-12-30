from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from classyra.schemas.analysis import StepSetting


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["grid", "random"]
    space: dict[str, list[float | int | str | bool]]
    n_iter: int = Field(10, ge=1, le=60)
    metric: str = "balanced_accuracy"


class TrainingOptions(BaseModel):
    """How a deep-learning run is optimized. Ignored by classical models."""

    model_config = ConfigDict(extra="forbid")
    epochs: int = Field(10, ge=1, le=1000)
    batch_size: int = Field(32, ge=1, le=4096)
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    learning_rate: float = Field(1e-3, gt=0, le=10)
    weight_decay: float = Field(0.01, ge=0, le=1)
    momentum: float = Field(0.9, ge=0, lt=1)
    scheduler: Literal["none", "cosine", "step", "plateau"] = "none"
    early_stopping: bool = True
    patience: int = Field(5, ge=1, le=100)
    monitor: str = "val_loss"
    grad_clip: float = Field(0.0, ge=0, le=1000)
    mixed_precision: bool = False
    device: Literal["auto", "cpu", "cuda"] = "auto"
    deterministic: bool = True


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str
    split_id: str
    model_key: str
    params: dict[str, float | int | str | bool] = {}
    steps: list[StepSetting] = []
    imbalance: Literal["none", "class_weight", "oversample", "undersample"] = "none"
    seed: int = Field(42, ge=0, le=2**31 - 1)
    positive_class: str | None = None
    representation: str | None = None
    feature_scaling: str | None = None
    row_limit: int = Field(0, ge=0)
    cross_validate: bool = False
    search: Search | None = None
    experiment_id: str | None = None
    experiment_name: str | None = Field(None, max_length=200)
    parent_run_id: str | None = None
    run_name: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=4000)
    objective: str | None = Field(None, max_length=2000)
    training: TrainingOptions | None = None


class RunUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=4000)
    baseline: bool | None = None


class ExperimentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, min_length=1, max_length=200)
    objective: str | None = Field(None, max_length=2000)


class RerunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=4000)
    accept_changes: bool = False


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formats: list[Literal["html", "pdf"]] = Field(["html", "pdf"], min_length=1, max_length=2)
