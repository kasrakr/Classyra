from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_ids: list[str] = Field(min_length=2, max_length=8)
    part: Literal["val", "test"] = "val"
    baseline_run_id: str | None = None


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    what: Literal["predictions", "importance", "learning_curve"]


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(max_length=255)
    data: str = Field(max_length=14_000_000)  # base64


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: ImageInput | None = None
    row: dict[str, Any] | None = None
    text: str | None = Field(None, max_length=100_000)
    sample_id: int | None = Field(None, ge=1)
    label: str | None = Field(None, max_length=500)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict[str, Any]] | None = Field(None, max_length=5000)
    texts: list[str] | None = Field(None, max_length=5000)
    csv: str | None = Field(None, max_length=10_000_000)
    images: list[ImageInput] | None = Field(None, max_length=100)
    top_k: int = Field(3, ge=1, le=20)
    thresholds: Literal["default", "tuned"] = "default"
