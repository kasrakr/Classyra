"""Model registry, training runs and experiments."""

import asyncio
import shutil
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from sqlalchemy import func, select

from classyra.api.deps import SessionDep
from classyra.db import models
from classyra.dl import registry as architectures
from classyra.errors import AppError
from classyra.storage import require_space
from classyra.ml import features, registry
from classyra.schemas.training import RunRequest
from classyra.services import training, transfer

router = APIRouter(tags=["experiments"])


@router.get("/models")
def list_models() -> dict:
    return {"models": registry.catalog(), "representations": features.REPRESENTATIONS}


@router.get("/deep/options")
def deep_options() -> dict:
    """Architectures, and the devices PyTorch can really use on this computer."""
    from classyra.dl import trainer

    return {"architectures": architectures.catalog(), "devices": trainer.devices()}


@router.get("/runs")
def list_runs(session: SessionDep, engine: Literal["deep", "classical"] | None = None) -> list[dict]:
    query = select(models.ExperimentRun).order_by(models.ExperimentRun.created_at.desc())
    if engine:
        deep = models.ExperimentRun.model_key.in_(list(architectures.MODELS))
        query = query.where(deep if engine == "deep" else ~deep)
    return [training.run_view(session, r, detail=False) for r in session.scalars(query.limit(100))]


@router.post("/runs/check")
def check_run(body: RunRequest, session: SessionDep) -> dict:
    return training.check(session, body.model_dump())


@router.post("/runs", status_code=202)
def create_run(body: RunRequest, session: SessionDep, request: Request) -> dict:
    settings = request.app.state.settings
    require_space(settings.artifact_root, 0, settings.min_free_bytes)
    with session.begin():
        run, task = training.create_run(session, body.model_dump(), request.app.state.settings.artifact_root)
        return {"run_id": run.id, "task_id": task.id}


@router.get("/runs/{run_id}")
def read_run(run_id: str, session: SessionDep) -> dict:
    return training.run_view(session, training.require_run(session, run_id))


@router.post("/runs/{run_id}/evaluate", status_code=202)
def evaluate_run(run_id: str, session: SessionDep, request: Request) -> dict:
    with session.begin():
        task = training.request_evaluation(session, run_id, request.app.state.settings.artifact_root)
        return {"task_id": task.id}


@router.get("/runs/{run_id}/model", response_class=FileResponse)
def download_model(run_id: str, session: SessionDep, request: Request,
                   kind: Literal["model", "checkpoint", "best_checkpoint", "preprocessor"] = "model"):
    run = training.require_run(session, run_id)
    artifact = next((a for a in training.artifacts_of(session, run.id) if a.kind == kind), None)
    root = request.app.state.settings.artifact_root
    if artifact is None or not (root / artifact.rel_path).is_file():
        raise AppError(404, "artifact_missing", "This run has no saved model file.")
    return FileResponse(root / artifact.rel_path, filename=f"classyra-{run_id}-{Path(artifact.rel_path).name}",
                        media_type="application/octet-stream")


def _experiment(session, experiment: models.Experiment) -> dict:
    version = session.get(models.DatasetVersion, experiment.version_id)
    dataset = session.get(models.Dataset, version.dataset_id)
    count = session.scalar(select(func.count()).select_from(models.ExperimentRun)
                           .where(models.ExperimentRun.experiment_id == experiment.id))
    split = session.get(models.SplitSet, experiment.split_set_id) if experiment.split_set_id else None
    return {"id": experiment.id, "name": experiment.name, "created_at": experiment.created_at,
            "dataset": {"id": dataset.id, "name": dataset.name}, "split": split.name if split else None,
            "target": (experiment.task_json or {}).get("target"),
            "task_type": (experiment.task_json or {}).get("task_type"), "runs": count,
            "objective": experiment.question, "intent": experiment.intent_json}


@router.get("/experiments")
def list_experiments(session: SessionDep) -> list[dict]:
    rows = session.scalars(select(models.Experiment).order_by(models.Experiment.created_at.desc()).limit(200))
    return [_experiment(session, e) for e in rows]


@router.get("/experiments/{experiment_id}")
def read_experiment(experiment_id: str, session: SessionDep) -> dict:
    experiment = session.get(models.Experiment, experiment_id)
    if experiment is None:
        raise AppError(404, "experiment_not_found", "No experiment has this ID.")
    runs = session.scalars(select(models.ExperimentRun).where(models.ExperimentRun.experiment_id == experiment_id)
                           .order_by(models.ExperimentRun.number.desc()))
    return _experiment(session, experiment) | {"items": [training.run_view(session, r, detail=False) for r in runs]}


@router.get("/experiments/{experiment_id}/export", response_class=Response)
def export_experiment(experiment_id: str, session: SessionDep, request: Request) -> Response:
    name, content = transfer.export(session, request.app.state.settings.artifact_root, experiment_id)
    return Response(content, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{name}"', "X-Content-Type-Options": "nosniff"})


def _import(request: Request, content: bytes) -> dict:
    settings = request.app.state.settings
    written: list[Path] = []
    try:
        with request.app.state.sessions() as session, session.begin():
            return transfer.load(session, settings.artifact_root, content, written)
    except BaseException:
        for folder in written:
            shutil.rmtree(folder, ignore_errors=True)
        raise


@router.post("/experiments/import", status_code=201)
async def import_experiment(request: Request) -> dict:
    """The archive is the raw request body."""
    settings = request.app.state.settings
    content = bytearray()
    async for chunk in request.stream():
        content += chunk
        if len(content) > transfer.MAX_ARCHIVE:
            raise AppError(413, "too_large", "The archive is larger than an experiment export can be.")
    require_space(settings.artifact_root, len(content), settings.min_free_bytes)
    return await asyncio.to_thread(_import, request, bytes(content))


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: str, session: SessionDep, request: Request) -> None:
    with session.begin():
        settings = request.app.state.settings
        training.delete_experiment(session, experiment_id, settings.artifact_root, settings.report_root)
