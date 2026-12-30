from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Modality = Literal["tabular", "text", "image", "fashionpedia"]
TaskType = Literal["binary", "multiclass", "multilabel"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FileDecl(Strict):
    name: str = Field(min_length=1, max_length=600)
    size_bytes: int = Field(ge=0)


class ImportCreate(Strict):
    modality: Modality
    files: list[FileDecl] = []


class ImportFile(BaseModel):
    file_id: int
    name: str
    size_bytes: int
    received: bool


class ImportSession(BaseModel):
    id: str
    modality: Modality
    source: str
    files: list[ImportFile]
    created_at: datetime
    inspect_task_id: str | None
    register_task_id: str | None


class ColumnInfo(BaseModel):
    name: str
    type: str
    missing: int
    unique: int
    constant: bool
    examples: list[str]


class TableProfile(BaseModel):
    rows: int
    columns: list[ColumnInfo]
    duplicate_rows: int
    constant_columns: list[str]
    candidate_labels: list[str]
    text_candidates: list[str]


class CategoryInfo(BaseModel):
    external_id: int
    name: str
    supercategory: str | None
    part: bool
    support: int


class FashionpediaReport(BaseModel):
    annotations: int
    images: int
    images_checked: int
    attribute_count: int
    attributes_used: int
    without_attributes: int
    crowd: int
    splits: list[str]
    categories: list[CategoryInfo]


class ImportReport(BaseModel):
    kind: Literal["table", "images", "fashionpedia"]
    warnings: list[str]
    errors: list[str]
    source: dict[str, Any] | None = None
    profile: TableProfile | None = None
    image_count: int | None = None
    class_counts: dict[str, int] | None = None
    manifest: str | None = None
    corrupt: list[str] | None = None
    fashionpedia: FashionpediaReport | None = None


class ImportDetail(BaseModel):
    session: ImportSession
    report: ImportReport | None


class InspectRequest(Strict):
    sheet: str | None = None


class ImportConfig(Strict):
    task_type: TaskType | None = None
    target_columns: list[str] = []
    text_columns: list[str] = []
    delimiter: str | None = Field(None, max_length=3)
    include_parts: bool = False
    include_crowd: bool = False
    min_attribute_support: int = Field(0, ge=0, le=1_000_000)


class PreviewRequest(Strict):
    config: ImportConfig


class PreviewImage(BaseModel):
    index: int
    label: str


class PreviewResult(BaseModel):
    errors: list[str]
    warnings: list[str]
    distribution: dict[str, int]
    labeled: int
    total: int
    columns: list[str] = []
    rows: list[list[str | None]] = []
    images: list[PreviewImage] = []


class RegisterRequest(Strict):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(None, max_length=2000)
    config: ImportConfig

    @field_validator("name")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The name is blank.")
        return value.strip()


class SyntheticRequest(Strict):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(None, max_length=2000)
    samples: int = Field(1000, ge=10, le=500_000)
    features: int = Field(10, ge=1, le=200)
    classes: int = Field(2, ge=2, le=20)
    separation: float = Field(2.0, ge=0, le=20)
    noise: float = Field(1.0, gt=0, le=20)
    weights: list[float] | None = None
    seed: int = Field(42, ge=0, le=2**31 - 1)
    distribution: Literal["gaussian", "mixture", "uniform"] = "gaussian"


class FashionpediaStatus(BaseModel):
    state: Literal["not_downloaded", "partial", "ready_to_import", "imported", "invalid"]
    found: list[str]
    missing: list[str]
    problems: list[str]
    inbox_path: str
    source_url: str
    license_note: str
    dataset_ids: list[str]


class LabelClass(BaseModel):
    id: int
    external_id: int | None
    name: str
    supercategory: str | None
    support: int


class LabelField(BaseModel):
    id: int
    name: str
    kind: str
    classes: list[LabelClass]


class DatasetSummary(BaseModel):
    id: str
    name: str
    description: str | None
    modality: str
    source: str
    task_type: str | None
    status: Literal["ready", "files_removed", "source_missing"]
    sample_count: int
    feature_count: int | None
    class_count: int
    fingerprint: str
    version: int
    size_bytes: int
    storage_path: str
    warning_count: int
    created_at: datetime
    updated_at: datetime


class DatasetDetail(DatasetSummary):
    warnings: list[str]
    license_note: str | None
    columns: list[ColumnInfo]
    label_fields: list[LabelField]
    summary: dict[str, Any]
    config: dict[str, Any] | None


class DatasetUpdate(Strict):
    name: str | None = Field(None, min_length=1, max_length=120)
    description: str | None = Field(None, max_length=2000)


class SampleRow(BaseModel):
    id: int
    index: int
    labels: dict[str, list[str]]
    values: dict[str, str | None] = {}
    source_split: str | None
    path: str | None
    has_image: bool


class Instance(BaseModel):
    image_id: int
    annotation_id: int
    category_id: int
    category: str
    attributes: list[LabelClass]
    bbox: list[float]
    iscrowd: bool
    image_license_id: int | None
    image_license: str | None
    original_url: str | None
    segmentation_points: int | None
    mask_available: bool


class SampleDetail(SampleRow):
    meta: dict[str, Any] | None
    group_key: str | None
    instance: Instance | None
