"""Catalog reads and changes."""

import io
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageOps
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from classyra.data_io import fashionpedia
from classyra.db import models
from classyra.db.base import utcnow
from classyra.errors import AppError
from classyra.schemas import data as schema


def latest_version(session: Session, dataset_id: str) -> models.DatasetVersion:
    return session.scalars(
        select(models.DatasetVersion)
        .where(models.DatasetVersion.dataset_id == dataset_id)
        .order_by(models.DatasetVersion.number.desc())
        .limit(1)
    ).one()


def require(session: Session, dataset_id: str) -> tuple[models.Dataset, models.DatasetVersion]:
    dataset = session.get(models.Dataset, dataset_id)
    if dataset is None:
        raise AppError(404, "dataset_not_found", "No dataset has this ID.")
    return dataset, latest_version(session, dataset_id)


def _status(dataset: models.Dataset, version: models.DatasetVersion) -> str:
    if version.state == "files_removed" or not Path(version.storage_path).is_dir():
        return "files_removed"
    if dataset.source == "fashionpedia":
        sources = (p["images"] for p in version.summary_json["splits"].values())
        if not all(Path(p).exists() for p in sources):
            return "source_missing"
    return "ready"


def summary(session: Session, dataset: models.Dataset, version: models.DatasetVersion) -> schema.DatasetSummary:
    # For Fashionpedia the category field is the headline; attributes are listed in the detail.
    first_field = session.scalars(
        select(models.LabelField).where(models.LabelField.version_id == version.id).order_by(models.LabelField.id)
    ).first()
    classes = 0
    if first_field:
        classes = session.scalar(
            select(func.count()).select_from(models.LabelClass).where(models.LabelClass.field_id == first_field.id)
        )
    return schema.DatasetSummary(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        modality=dataset.modality,
        source=dataset.source,
        task_type=dataset.task_type,
        status=_status(dataset, version),
        sample_count=version.sample_count,
        feature_count=(version.summary_json or {}).get("features"),
        class_count=classes,
        fingerprint=version.fingerprint,
        version=version.number,
        size_bytes=version.size_bytes,
        storage_path=version.storage_path,
        warning_count=len(version.warnings_json or []),
        created_at=dataset.created_at,
        updated_at=dataset.updated_at or dataset.created_at,
    )


def fields(session: Session, version_id: str) -> list[schema.LabelField]:
    result = []
    for field in session.scalars(
        select(models.LabelField).where(models.LabelField.version_id == version_id).order_by(models.LabelField.id)
    ):
        classes = session.scalars(
            select(models.LabelClass)
            .where(models.LabelClass.field_id == field.id)
            .order_by(models.LabelClass.support.desc(), models.LabelClass.id)
        )
        result.append(
            schema.LabelField(
                id=field.id,
                name=field.name,
                kind=field.kind,
                classes=[schema.LabelClass.model_validate(c, from_attributes=True) for c in classes],
            )
        )
    return result


def detail(session: Session, dataset_id: str) -> schema.DatasetDetail:
    dataset, version = require(session, dataset_id)
    info = version.summary_json or {}
    return schema.DatasetDetail(
        **summary(session, dataset, version).model_dump(),
        warnings=version.warnings_json or [],
        license_note=version.license_note,
        columns=info.get("columns", []),
        label_fields=fields(session, version.id),
        summary={k: v for k, v in info.items() if k != "columns"},
        config=version.config_json,
    )


def _labels(session: Session, sample_ids: list[int]) -> dict[int, dict[str, list[str]]]:
    rows = session.execute(
        select(models.SampleLabel.sample_id, models.LabelField.name, models.LabelClass.name)
        .join(models.LabelClass, models.LabelClass.id == models.SampleLabel.class_id)
        .join(models.LabelField, models.LabelField.id == models.LabelClass.field_id)
        .where(models.SampleLabel.sample_id.in_(sample_ids))
        .order_by(models.LabelClass.id)
    )
    result: dict[int, dict[str, list[str]]] = {i: {} for i in sample_ids}
    for sample_id, field, name in rows:
        result[sample_id].setdefault(field, []).append(name)
    return result


def cell(value) -> str | None:
    if value is None or value != value:  # NaN
        return None
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)[:500]


def _table_values(version: models.DatasetVersion, row_keys: list[int]) -> dict[int, dict[str, str | None]]:
    path = Path(version.storage_path) / "data.parquet"
    if not path.is_file() or not row_keys:
        return {}
    wanted, result, start = set(row_keys), {}, 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=10_000):
        for key in [k for k in wanted if start <= k < start + batch.num_rows]:
            row = batch.slice(key - start, 1).to_pylist()[0]
            result[key] = {name: cell(value) for name, value in row.items()}
        start += batch.num_rows
        if len(result) == len(wanted):
            break
    return result


def samples(
    session: Session, dataset_id: str, limit: int, offset: int, class_id: int | None
) -> tuple[list[schema.SampleRow], int]:
    dataset, version = require(session, dataset_id)
    query = select(models.Sample).where(models.Sample.version_id == version.id)
    if class_id is not None:
        query = query.join(models.SampleLabel, models.SampleLabel.sample_id == models.Sample.id).where(
            models.SampleLabel.class_id == class_id
        )
    total = session.scalar(select(func.count()).select_from(query.subquery()))
    rows = session.scalars(query.order_by(models.Sample.index).limit(limit).offset(offset)).all()
    labels = _labels(session, [r.id for r in rows])
    values = _table_values(version, [r.row_key for r in rows if r.row_key is not None])
    has_image = dataset.modality == "image" and _status(dataset, version) == "ready"
    return [
        schema.SampleRow(
            id=r.id,
            index=r.index,
            labels=labels[r.id],
            values=values.get(r.row_key, {}),
            source_split=r.source_split,
            path=(r.meta_json or {}).get("original_path") or r.rel_path,
            has_image=has_image,
        )
        for r in rows
    ], total


def _require_sample(session: Session, version_id: str, sample_id: int) -> models.Sample:
    sample = session.get(models.Sample, sample_id)
    if sample is None or sample.version_id != version_id:
        raise AppError(404, "sample_not_found", "No sample has this ID in this dataset.")
    return sample


def _segmentation(version: models.DatasetVersion, ref: str | None):
    path = Path(version.storage_path) / "segmentations.jsonl"
    if not ref or not path.is_file():
        return None
    offset, length = map(int, ref.split(":"))
    with path.open("rb") as handle:
        handle.seek(offset)
        return json.loads(handle.read(length))


def sample_detail(session: Session, dataset_id: str, sample_id: int) -> schema.SampleDetail:
    dataset, version = require(session, dataset_id)
    sample = _require_sample(session, version.id, sample_id)
    values = _table_values(version, [sample.row_key]) if sample.row_key is not None else {}
    instance = None
    row = session.get(models.FashionpediaInstance, sample_id)
    if row:
        classes = {(f.name, c.external_id): c for f in fields(session, version.id) for c in f.classes}
        segmentation = _segmentation(version, row.segmentation_ref)
        points = None
        if isinstance(segmentation, list):
            points = sum(len(p) // 2 for p in segmentation if isinstance(p, list))
        license_info = version.summary_json.get("licenses", {}).get(str(row.image_license_id))
        instance = schema.Instance(
            image_id=row.image_id,
            annotation_id=row.annotation_id,
            category_id=row.category_id,
            category=classes[("category", row.category_id)].name,
            attributes=[classes[("attributes", a)] for a in row.attribute_ids_json],
            bbox=row.bbox_json,
            iscrowd=row.iscrowd,
            image_license_id=row.image_license_id,
            image_license=license_info.get("name") if license_info else None,
            original_url=row.original_url,
            segmentation_points=points,
            mask_available=bool(points) or isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list),
        )
    return schema.SampleDetail(
        id=sample.id,
        index=sample.index,
        labels=_labels(session, [sample.id])[sample.id],
        values=values.get(sample.row_key, {}),
        source_split=sample.source_split,
        path=(sample.meta_json or {}).get("original_path") or sample.rel_path,
        has_image=dataset.modality == "image" and _status(dataset, version) == "ready",
        meta=sample.meta_json,
        group_key=sample.group_key,
        instance=instance,
    )


def jpeg(image: Image.Image, size: int) -> bytes:
    image = image.convert("RGB")
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def sample_image(session: Session, dataset_id: str, sample_id: int, variant: str) -> bytes:
    """One downscaled JPEG, made on demand. Thumbnails and crops are cached on disk."""
    dataset, version = require(session, dataset_id)
    sample = _require_sample(session, version.id, sample_id)
    if dataset.modality != "image" or _status(dataset, version) != "ready":
        raise AppError(409, "images_unavailable", "The image files for this dataset are not available.")
    folder = Path(version.storage_path)
    cache = folder / "previews" / f"{sample_id}-{variant}.jpg"
    if cache.is_file():
        return cache.read_bytes()
    try:
        row = session.get(models.FashionpediaInstance, sample_id)
        if row is None:
            if variant in ("crop", "mask"):
                raise AppError(404, "no_crop", "This sample is a whole image.")
            with Image.open(folder / sample.rel_path) as source:
                data = jpeg(ImageOps.exif_transpose(source), 240 if variant == "thumb" else 1024)
        else:
            source_path = version.summary_json["splits"][row.source_split]["images"]
            raw = fashionpedia.read_image(source_path, sample.rel_path)
            if variant == "source":
                with Image.open(io.BytesIO(raw)) as source:
                    data = jpeg(source, 1024)
            else:
                segmentation = _segmentation(version, row.segmentation_ref) if variant == "mask" else None
                picture = fashionpedia.crop(raw, row.bbox_json, segmentation, masked=variant == "mask")
                data = jpeg(picture, 240 if variant == "thumb" else 640)
    except AppError:
        raise
    except Exception as error:
        detail_text = "No mask can be drawn for this annotation." if "mask" in str(error) else "The image cannot be read."
        raise AppError(404, "image_unreadable", detail_text) from error
    if variant in ("thumb", "crop", "mask"):
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(data)
    return data


def update(session: Session, dataset_id: str, changes: schema.DatasetUpdate) -> None:
    dataset, _ = require(session, dataset_id)
    if changes.name is not None:
        if not changes.name.strip():
            raise AppError(422, "blank_name", "The name is blank.")
        dataset.name = changes.name.strip()
    if "description" in changes.model_fields_set:
        dataset.description = changes.description or None
    dataset.updated_at = utcnow()


def _refuse_if_used(session: Session, version_id: str) -> None:
    used = session.scalar(
        select(func.count()).select_from(models.Experiment).where(models.Experiment.version_id == version_id)
    )
    if used:
        raise AppError(409, "dataset_in_use", "Experiments use this dataset version, so it cannot be removed. Delete those experiments first.")


def _owned_folder(version: models.DatasetVersion, dataset_root: Path) -> Path:
    """The dataset's own folder. Never delete anything outside the dataset root."""
    folder = Path(version.storage_path).parent.resolve()
    if folder.parent != dataset_root.resolve():
        raise AppError(409, "outside_dataset_root", f"These files are outside the dataset folder: {folder}")
    return folder


def remove_record(session: Session, dataset_id: str) -> None:
    dataset, version = require(session, dataset_id)
    _refuse_if_used(session, version.id)
    session.execute(delete(models.DatasetVersion).where(models.DatasetVersion.dataset_id == dataset_id))
    session.delete(dataset)


def remove_files(session: Session, dataset_id: str, dataset_root: Path) -> None:
    dataset, version = require(session, dataset_id)
    _refuse_if_used(session, version.id)
    folder = _owned_folder(version, dataset_root)
    if folder.exists():
        shutil.rmtree(folder)
    version.state = "files_removed"
    version.size_bytes = 0
    dataset.updated_at = utcnow()
