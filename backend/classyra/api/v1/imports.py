import asyncio
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from fastapi import APIRouter, Request, Response
from PIL import Image, ImageOps

from classyra.api.deps import SessionDep, SettingsDep
from classyra.data_io import fashionpedia
from classyra.data_io.errors import ImportProblem
from classyra.data_io.files import safe_relative
from classyra.data_io.mapping import apply_mapping
from classyra.data_io.tabular import TABULAR_EXTENSIONS, TEXT_EXTENSIONS
from classyra.domain.tasks import ACTIVE
from classyra.errors import AppError
from classyra.storage import require_space
from classyra.repositories.tasks import TaskRepository
from classyra.schemas import data as schema
from classyra.schemas.api import TaskRef
from classyra.services import datasets, staging
from classyra.tasks.imports import fashionpedia_selection

router = APIRouter(prefix="/imports", tags=["imports"])
PREVIEW_ROWS = 20
PREVIEW_IMAGES = 24


def _busy(session, folder_session: dict) -> bool:
    repository = TaskRepository(session)
    ids = (folder_session["inspect_task_id"], folder_session["register_task_id"])
    return any((task := repository.get(i)) and task.state in ACTIVE for i in ids if i)


def _start(session, settings, folder: Path, record: dict, kind: str, key: str, payload: dict) -> TaskRef:
    with session.begin():
        if _busy(session, record):
            raise AppError(409, "import_busy", "This import is still being processed.")
        task = TaskRepository(session).create(kind, {"folder": str(folder), **payload})
        record[key] = task.id
        staging.write_json(folder / "session.json", record)
    return TaskRef(task_id=task.id)


def _check_files(body: schema.ImportCreate, settings) -> list[dict]:
    files = [{"name": safe_relative(f.name), "size_bytes": f.size_bytes} for f in body.files]
    if body.modality == "fashionpedia":
        if files:
            raise AppError(422, "no_upload", "Fashionpedia is read from the inbox folder, not uploaded.")
        return files
    if not files:
        raise AppError(422, "no_files", "Choose a file.")
    if len(files) > settings.max_archive_files:
        raise AppError(413, "too_many_files", f"At most {settings.max_archive_files:,} files can be imported.")
    if sum(f["size_bytes"] for f in files) > settings.max_upload_bytes:
        raise AppError(413, "too_large", "The files are larger than the configured upload limit.")
    extensions = [Path(f["name"]).suffix.lower() for f in files]
    if body.modality in ("tabular", "text"):
        allowed = TABULAR_EXTENSIONS if body.modality == "tabular" else TEXT_EXTENSIONS
        if len(files) != 1:
            raise AppError(422, "one_file", "Choose one data file.")
        if extensions[0] == ".xls":
            raise AppError(422, "xls", "The old .xls format is not supported. Save the sheet as .xlsx or CSV.")
        if extensions[0] not in allowed:
            raise AppError(422, "file_type", f"Accepted file types: {', '.join(allowed)}.")
    elif len(files) == 1 and extensions[0] != ".zip":
        raise AppError(422, "file_type", "Choose a .zip archive of class folders, or choose a whole folder.")
    if any(f["size_bytes"] == 0 for f in files) and len(files) == 1:
        raise AppError(422, "empty_file", "The file is empty.")
    return files


@router.get("", response_model=list[schema.ImportSession])
def list_imports(settings: SettingsDep):
    root = settings.data_dir / "imports"
    found = []
    for path in root.glob("*/session.json") if root.is_dir() else []:
        found.append(staging.read_json(path))
    return sorted(found, key=lambda s: s["created_at"], reverse=True)


@router.post("", status_code=201, response_model=schema.ImportSession)
def create_import(body: schema.ImportCreate, settings: SettingsDep):
    try:
        files = _check_files(body, settings)
    except ImportProblem as problem:
        raise AppError(422, "unsafe_name", str(problem)) from problem
    require_space(settings.data_dir, sum(f["size_bytes"] for f in files), settings.min_free_bytes)
    source = "inbox" if body.modality == "fashionpedia" else "upload"
    return staging.create(settings.data_dir, body.modality, source, files)


@router.put("/{import_id}/files/{file_id}", response_model=schema.ImportFile)
async def upload_file(import_id: str, file_id: int, request: Request, settings: SettingsDep):
    """Raw request body, streamed to disk so size is enforced as bytes arrive."""
    folder, record = staging.load(settings.data_dir, import_id)
    if not 0 <= file_id < len(record["files"]):
        raise AppError(404, "file_not_found", "This import has no such file.")
    file = record["files"][file_id]
    target = staging.upload_path(folder, file)
    partial = target.with_name(target.name + ".part")
    received = 0
    try:
        with partial.open("wb") as handle:
            async for chunk in request.stream():
                received += len(chunk)
                if received > file["size_bytes"]:
                    raise AppError(413, "too_large", "More bytes arrived than were declared.")
                await asyncio.to_thread(handle.write, chunk)
        if received != file["size_bytes"]:
            raise AppError(400, "incomplete", "The transfer stopped early. Try again.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    # Re-read: parallel uploads update the same record. Nothing awaits between read and write.
    folder, record = staging.load(settings.data_dir, import_id)
    record["files"][file_id]["received"] = True
    staging.write_json(folder / "session.json", record)
    return record["files"][file_id]


@router.post("/{import_id}/inspect", status_code=202, response_model=TaskRef)
def inspect_import(import_id: str, body: schema.InspectRequest, session: SessionDep, settings: SettingsDep):
    folder, record = staging.load(settings.data_dir, import_id)
    if not all(f["received"] for f in record["files"]):
        raise AppError(409, "not_received", "Some files have not arrived yet.")
    payload = {
        "sheet": body.sheet,
        "inbox": str(settings.fashionpedia_inbox),
        "limits": {
            "max_archive_files": settings.max_archive_files,
            "max_archive_expanded_bytes": settings.max_archive_expanded_bytes,
            "max_image_pixels": settings.max_image_pixels,
        },
    }
    return _start(session, settings, folder, record, "import.inspect", "inspect_task_id", payload)


@router.get("/{import_id}", response_model=schema.ImportDetail)
def read_import(import_id: str, session: SessionDep, settings: SettingsDep):
    folder, record = staging.load(settings.data_dir, import_id)
    report_path = folder / "report.json"
    report = staging.read_json(report_path) if report_path.is_file() else None
    return schema.ImportDetail(session=record, report=report)


def _inspected(settings, import_id: str) -> tuple[Path, dict, dict]:
    folder, record = staging.load(settings.data_dir, import_id)
    if not (folder / "report.json").is_file():
        raise AppError(409, "not_inspected", "Validate the files first.")
    return folder, record, staging.read_json(folder / "report.json")


@router.post("/{import_id}/preview", response_model=schema.PreviewResult)
def preview_import(import_id: str, body: schema.PreviewRequest, settings: SettingsDep):
    """What registering with this configuration would produce. Changes nothing."""
    folder, record, report = _inspected(settings, import_id)
    config = body.config.model_dump()
    if record["modality"] in ("tabular", "text"):
        frame = pd.read_parquet(folder / "table.parquet").astype(object)
        frame = frame.apply(lambda s: s.map(lambda v: list(v) if hasattr(v, "tolist") else v))
        mapping = apply_mapping(frame, record["modality"], config)
        shown = [*config["text_columns"], *config["target_columns"]] if record["modality"] == "text" else []
        columns = [c for c in dict.fromkeys(shown) if c in frame.columns] or list(frame.columns[:50])
        rows = [[datasets.cell(v) for v in row] for row in frame[columns].head(PREVIEW_ROWS).itertuples(index=False)]
        return schema.PreviewResult(
            errors=mapping["errors"],
            warnings=mapping["warnings"],
            distribution=dict(list(mapping["distribution"].items())[:100]),
            labeled=mapping["labeled"],
            total=len(frame),
            columns=columns,
            rows=rows,
        )
    if record["modality"] == "image":
        samples = staging.read_json(folder / "samples.json")
        per_class: Counter = Counter()
        shown = []
        for index, sample in enumerate(samples):
            if per_class[sample["label"]] < 4 and len(shown) < PREVIEW_IMAGES:
                per_class[sample["label"]] += 1
                shown.append(schema.PreviewImage(index=index, label=sample["label"]))
        return schema.PreviewResult(
            errors=report["errors"],
            warnings=[],
            distribution=report["class_counts"],
            labeled=len(samples),
            total=len(samples),
            images=sorted(shown, key=lambda i: i.label),
        )
    info = staging.read_json(folder / "fashionpedia.json")
    frame = fashionpedia_selection(folder, info, config, ["category_id", "iscrowd"])
    total = pq.ParquetFile(folder / "instances.parquet").metadata.num_rows
    distribution = {info["categories"][str(k)]["name"]: int(v) for k, v in frame["category_id"].value_counts().items()}
    shown = [
        schema.PreviewImage(index=int(index), label=info["categories"][str(category)]["name"])
        for category, index in frame.reset_index().groupby("category_id")["index"].first().items()
    ][:PREVIEW_IMAGES]
    return schema.PreviewResult(
        errors=[] if len(frame) else ["No annotations remain with these options."],
        warnings=[],
        distribution=distribution,
        labeled=len(frame),
        total=total,
        images=shown,
    )


@router.get("/{import_id}/images/{index}", response_class=Response)
def preview_image(import_id: str, index: int, settings: SettingsDep):
    folder, record, _ = _inspected(settings, import_id)
    try:
        if record["modality"] == "image":
            sample = staging.read_json(folder / "samples.json")[index]
            with Image.open(folder / sample["stored"]) as source:
                data = datasets.jpeg(ImageOps.exif_transpose(source), 240)
        else:
            columns = ["split", "file_name", "bbox"]
            row = pd.read_parquet(folder / "instances.parquet", columns=columns).iloc[index]
            info = staging.read_json(folder / "fashionpedia.json")
            raw = fashionpedia.read_image(info["splits"][row["split"]]["images"], row["file_name"])
            data = datasets.jpeg(fashionpedia.crop(raw, list(row["bbox"])), 240)
    except (IndexError, OSError, KeyError) as error:
        raise AppError(404, "image_unreadable", "The image cannot be read.") from error
    return Response(data, media_type="image/jpeg")


@router.post("/{import_id}/register", status_code=202, response_model=TaskRef)
def register_import(import_id: str, body: schema.RegisterRequest, session: SessionDep, settings: SettingsDep):
    folder, record, report = _inspected(settings, import_id)
    if report["errors"]:
        raise AppError(409, "invalid_import", " ".join(report["errors"]))
    payload = {
        "name": body.name,
        "description": body.description,
        "config": body.config.model_dump(),
        "dataset_root": str(settings.dataset_root),
    }
    return _start(session, settings, folder, record, "import.register", "register_task_id", payload)


@router.delete("/{import_id}", status_code=204, response_class=Response)
def discard_import(import_id: str, session: SessionDep, settings: SettingsDep):
    folder, record = staging.load(settings.data_dir, import_id)
    if _busy(session, record):
        raise AppError(409, "import_busy", "Cancel the running task before discarding this import.")
    staging.remove(folder)
    return Response(status_code=204)
