from typing import Annotated, Literal

from fastapi import APIRouter, Query, Response
from sqlalchemy import select

from classyra.api.deps import SessionDep, SettingsDep
from classyra.data_io import fashionpedia
from classyra.db import models
from classyra.errors import AppError
from classyra.repositories.tasks import TaskRepository
from classyra.schemas import data as schema
from classyra.schemas.api import TaskRef
from classyra.schemas.common import Page
from classyra.services import datasets

router = APIRouter(tags=["datasets"])


@router.get("/datasets", response_model=Page[schema.DatasetSummary])
def list_datasets(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    query = select(models.Dataset).order_by(models.Dataset.created_at.desc())
    rows = session.scalars(query.limit(limit).offset(offset)).all()
    items = [datasets.summary(session, row, datasets.latest_version(session, row.id)) for row in rows]
    total = len(session.scalars(select(models.Dataset.id)).all())
    return Page[schema.DatasetSummary](items=items, total=total, limit=limit, offset=offset)


@router.post("/datasets/synthetic", status_code=202, response_model=TaskRef)
def create_synthetic(body: schema.SyntheticRequest, session: SessionDep, settings: SettingsDep):
    if body.weights is not None:
        if len(body.weights) != body.classes or any(w <= 0 for w in body.weights):
            raise AppError(422, "bad_weights", "Give one positive weight for each class.")
    if body.samples < body.classes:
        raise AppError(422, "too_few_samples", "There must be at least one sample per class.")
    if body.samples * body.features > 20_000_000:
        raise AppError(422, "too_large", "Samples × features is limited to 20 million.")
    payload = {
        "name": body.name.strip() or "Synthetic data",
        "description": body.description,
        "dataset_root": str(settings.dataset_root),
        "config": body.model_dump(exclude={"name", "description"}),
    }
    with session.begin():
        task = TaskRepository(session).create("synthetic.generate", payload)
    return TaskRef(task_id=task.id)


@router.get("/datasets/{dataset_id}", response_model=schema.DatasetDetail)
def read_dataset(dataset_id: str, session: SessionDep):
    return datasets.detail(session, dataset_id)


@router.patch("/datasets/{dataset_id}", response_model=schema.DatasetDetail)
def update_dataset(dataset_id: str, body: schema.DatasetUpdate, session: SessionDep):
    with session.begin():
        datasets.update(session, dataset_id, body)
    return datasets.detail(session, dataset_id)


def _confirm(session, dataset_id: str, confirm: str) -> None:
    dataset, _ = datasets.require(session, dataset_id)
    if confirm != dataset.name:
        raise AppError(409, "not_confirmed", "Type the dataset's exact name to confirm.")


@router.delete("/datasets/{dataset_id}", status_code=204, response_class=Response)
def remove_from_catalog(dataset_id: str, confirm: str, session: SessionDep):
    """Removes the metadata only. Files stay on disk."""
    with session.begin():
        _confirm(session, dataset_id, confirm)
        datasets.remove_record(session, dataset_id)
    return Response(status_code=204)


@router.delete("/datasets/{dataset_id}/files", status_code=204, response_class=Response)
def remove_local_files(dataset_id: str, confirm: str, session: SessionDep, settings: SettingsDep):
    """Deletes Classyra's copy of the files. The Fashionpedia inbox is never touched."""
    with session.begin():
        _confirm(session, dataset_id, confirm)
        datasets.remove_files(session, dataset_id, settings.dataset_root)
    return Response(status_code=204)


@router.get("/datasets/{dataset_id}/samples", response_model=Page[schema.SampleRow])
def list_samples(
    dataset_id: str,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 24,
    offset: Annotated[int, Query(ge=0)] = 0,
    class_id: int | None = None,
):
    items, total = datasets.samples(session, dataset_id, limit, offset, class_id)
    return Page[schema.SampleRow](items=items, total=total, limit=limit, offset=offset)


@router.get("/datasets/{dataset_id}/samples/{sample_id}", response_model=schema.SampleDetail)
def read_sample(dataset_id: str, sample_id: int, session: SessionDep):
    return datasets.sample_detail(session, dataset_id, sample_id)


@router.get("/datasets/{dataset_id}/samples/{sample_id}/image", response_class=Response)
def read_sample_image(
    dataset_id: str,
    sample_id: int,
    session: SessionDep,
    variant: Literal["thumb", "source", "crop", "mask"] = "thumb",
):
    return Response(datasets.sample_image(session, dataset_id, sample_id, variant), media_type="image/jpeg")


@router.get("/fashionpedia/status", response_model=schema.FashionpediaStatus)
def fashionpedia_status(session: SessionDep, settings: SettingsDep):
    found = fashionpedia.locate(settings.fashionpedia_inbox)
    ids = session.scalars(select(models.Dataset.id).where(models.Dataset.source == "fashionpedia")).all()
    state = "imported" if ids and found["state"] == "ready_to_import" else found["state"]
    return schema.FashionpediaStatus(
        state=state,
        found=found["found"],
        missing=found["missing"],
        problems=found["problems"],
        inbox_path=str(settings.fashionpedia_inbox),
        source_url=fashionpedia.SOURCE_URL,
        license_note=fashionpedia.LICENSE_NOTE,
        dataset_ids=list(ids),
    )
