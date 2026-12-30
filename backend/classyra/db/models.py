"""Initial schema (docs/DATA_MODEL.md). Only the columns needed so far.

Large content lives on disk; rows hold metadata and relative paths.
"""

from datetime import datetime

from sqlalchemy import JSON, ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from classyra.db.base import Base, UTCDateTime, new_id, utcnow


def pk() -> Mapped[str]:
    return mapped_column(primary_key=True, default=new_id)


def created() -> Mapped[datetime]:
    return mapped_column(UTCDateTime, default=utcnow)


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = pk()
    name: Mapped[str]
    modality: Mapped[str]
    source: Mapped[str]
    description: Mapped[str | None]
    task_type: Mapped[str | None]
    updated_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    created_at: Mapped[datetime] = created()


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "number"),)
    id: Mapped[str] = pk()
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    number: Mapped[int]
    state: Mapped[str]
    fingerprint: Mapped[str | None]
    manifest_path: Mapped[str | None]
    sample_count: Mapped[int | None]
    size_bytes: Mapped[int | None]
    storage_path: Mapped[str | None]
    license_note: Mapped[str | None]
    config_json: Mapped[dict | None] = mapped_column(JSON)
    summary_json: Mapped[dict | None] = mapped_column(JSON)
    warnings_json: Mapped[list | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = created()


class ModelDefinition(Base):
    __tablename__ = "model_definitions"
    id: Mapped[str] = pk()
    key: Mapped[str] = mapped_column(unique=True)
    family: Mapped[str]
    modalities_json: Mapped[list] = mapped_column(JSON, default=list)
    task_types_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = created()


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = pk()
    name: Mapped[str]
    question: Mapped[str | None]
    version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), index=True)
    task_json: Mapped[dict | None] = mapped_column(JSON)
    split_set_id: Mapped[str | None] = mapped_column(ForeignKey("split_sets.id", name="fk_experiments_split"), index=True)
    intent_json: Mapped[dict | None] = mapped_column(JSON)  # model family and configuration first intended
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    created_at: Mapped[datetime] = created()


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    __table_args__ = (UniqueConstraint("experiment_id", "number"),)
    id: Mapped[str] = pk()
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    number: Mapped[int]
    parent_run_id: Mapped[str | None] = mapped_column(ForeignKey("experiment_runs.id"))
    model_definition_id: Mapped[str | None] = mapped_column(ForeignKey("model_definitions.id"))
    task_id: Mapped[str | None] = mapped_column(ForeignKey("tasks.id"))
    state: Mapped[str]
    name: Mapped[str | None]
    notes: Mapped[str | None]
    is_baseline: Mapped[bool] = mapped_column(default=False, server_default="0")
    provenance_json: Mapped[dict | None] = mapped_column(JSON)  # facts as they were when the run was registered
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    seed: Mapped[int | None]
    model_key: Mapped[str | None]
    model_version: Mapped[str | None]
    dataset_fingerprint: Mapped[str | None]
    split_fingerprint: Mapped[str | None]
    summary_json: Mapped[dict | None] = mapped_column(JSON)
    warnings_json: Mapped[list | None] = mapped_column(JSON)
    env_json: Mapped[dict | None] = mapped_column(JSON)
    metrics_json: Mapped[dict | None] = mapped_column(JSON)
    test_json: Mapped[dict | None] = mapped_column(JSON)
    test_evaluation_count: Mapped[int] = mapped_column(default=0, server_default="0")
    evaluation_task_id: Mapped[str | None] = mapped_column(ForeignKey("tasks.id", name="fk_runs_evaluation_task"))
    error_json: Mapped[dict | None] = mapped_column(JSON)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    created_at: Mapped[datetime] = created()


class ArtifactReference(Base):
    __tablename__ = "artifacts"
    __table_args__ = (UniqueConstraint("rel_path"),)
    id: Mapped[str] = pk()
    owner_type: Mapped[str]
    owner_id: Mapped[str] = mapped_column(index=True)
    kind: Mapped[str]
    rel_path: Mapped[str]
    sha256: Mapped[str]
    size_bytes: Mapped[int]
    media_type: Mapped[str | None]
    created_at: Mapped[datetime] = created()


class Task(Base):
    __tablename__ = "tasks"
    id: Mapped[str] = pk()
    kind: Mapped[str]
    state: Mapped[str] = mapped_column(index=True)
    # which queued task starts first: higher goes first, then older
    priority: Mapped[int] = mapped_column(default=0, server_default="0")
    stage: Mapped[str]
    current: Mapped[int | None]
    total: Mapped[int | None]
    unit: Mapped[str | None]
    cancel_requested_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    worker_pid: Mapped[int | None]
    heartbeat_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)
    result_ref: Mapped[str | None]
    error_json: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = created()
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)


class TaskEvent(Base):
    __tablename__ = "task_events"
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), primary_key=True)
    seq: Mapped[int] = mapped_column(primary_key=True)
    type: Mapped[str]
    data_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = created()


class Sample(Base):
    """Index of one example. Values stay in Parquet or image files."""

    __tablename__ = "samples"
    __table_args__ = (UniqueConstraint("version_id", "index"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id", ondelete="CASCADE"))
    index: Mapped[int]
    rel_path: Mapped[str | None]
    row_key: Mapped[int | None]
    group_key: Mapped[str | None]
    source_split: Mapped[str | None]
    meta_json: Mapped[dict | None] = mapped_column(JSON)


class LabelField(Base):
    __tablename__ = "label_fields"
    __table_args__ = (UniqueConstraint("version_id", "name"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id", ondelete="CASCADE"))
    name: Mapped[str]
    kind: Mapped[str]  # "single" or "multi"
    origin: Mapped[str]


class LabelClass(Base):
    __tablename__ = "label_classes"
    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("label_fields.id", ondelete="CASCADE"), index=True)
    external_id: Mapped[int | None]
    name: Mapped[str]
    supercategory: Mapped[str | None]
    support: Mapped[int]


class SampleLabel(Base):
    __tablename__ = "sample_labels"
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), primary_key=True)
    class_id: Mapped[int] = mapped_column(
        ForeignKey("label_classes.id", ondelete="CASCADE"), primary_key=True, index=True
    )


class FashionpediaInstance(Base):
    __tablename__ = "fashionpedia_instances"
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), primary_key=True)
    source_split: Mapped[str]
    image_id: Mapped[int]
    annotation_id: Mapped[int]
    category_id: Mapped[int]
    attribute_ids_json: Mapped[list] = mapped_column(JSON)
    bbox_json: Mapped[list] = mapped_column(JSON)
    segmentation_ref: Mapped[str | None]  # "offset:length" in segmentations.jsonl
    iscrowd: Mapped[bool]
    image_license_id: Mapped[int | None]
    original_url: Mapped[str | None]


class SplitSet(Base):
    """A saved train/validation/test assignment, reusable by training."""

    __tablename__ = "split_sets"
    id: Mapped[str] = pk()
    version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True)
    name: Mapped[str]
    config_json: Mapped[dict] = mapped_column(JSON)
    summary_json: Mapped[dict] = mapped_column(JSON)
    fingerprint: Mapped[str]
    created_at: Mapped[datetime] = created()


class SplitAssignment(Base):
    __tablename__ = "split_assignments"
    split_set_id: Mapped[str] = mapped_column(ForeignKey("split_sets.id", ondelete="CASCADE"), primary_key=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), primary_key=True, index=True)
    part: Mapped[str]  # "train", "val" or "test"
    fold: Mapped[int | None]  # cross-validation fold, training rows only


class PreprocessingConfig(Base):
    """An ordered list of steps and parameters. Fitted values are never stored here."""

    __tablename__ = "preprocessing_configs"
    id: Mapped[str] = pk()
    name: Mapped[str] = mapped_column(unique=True)
    modality: Mapped[str]
    steps_json: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)
