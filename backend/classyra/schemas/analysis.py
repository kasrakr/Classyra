from typing import Any, Literal

from pydantic import Field, field_validator

from classyra.schemas.data import Strict

Part = Literal["train", "val", "test"]


class CurveItem(Strict):
    key: str
    params: dict[str, float] = {}


class CurvesRequest(Strict):
    items: list[CurveItem] = Field(min_length=1, max_length=4)


class IntervalRequest(CurveItem):
    low: float | None = None
    high: float | None = None


class SampleRequest(CurveItem):
    size: int = Field(1000, ge=1, le=100_000)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class Rows(Strict):
    """Which rows of a variable to look at. Without a split, all of them."""

    variable: str
    split_id: str | None = None
    part: Part = "train"


class FitRequest(Rows):
    key: str
    trials: int | None = Field(None, ge=1, le=1000)


class GofRequest(FitRequest):
    params: dict[str, float] | None = None
    seed: int = Field(0, ge=0, le=2**31 - 1)


class SplitRequest(Strict):
    name: str = Field(min_length=1, max_length=120)
    field: str | None = None
    strategy: Literal["random", "stratified", "group", "stratified_group", "predefined"] = "stratified"
    ratios: list[float] = Field([0.7, 0.15, 0.15], min_length=3, max_length=3)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    group_column: str | None = None
    keep_duplicates: bool = True
    folds: int = Field(0, ge=0, le=10)

    @field_validator("folds")
    @classmethod
    def not_one(cls, value):
        if value == 1:
            raise ValueError("cross-validation needs at least 2 folds")
        return value


class StepSetting(Strict):
    id: str
    enabled: bool = True
    params: dict[str, Any] = {}


class ConfigRequest(Strict):
    name: str = Field(min_length=1, max_length=120)
    modality: Literal["tabular", "image", "text"]
    steps: list[StepSetting]


class PrepPreviewRequest(Strict):
    split_id: str
    steps: list[StepSetting]
    offset: int = Field(0, ge=0)
