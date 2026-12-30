"""Experiment Management: run history, records, files, re-runs and reports."""

import json
from datetime import date
from typing import Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import FileResponse
from sqlalchemy import select

from classyra.api.deps import SessionDep
from classyra.db import models
from classyra.errors import AppError
from classyra.schemas.training import ExperimentUpdate, ReportRequest, RerunRequest, RunUpdate
from classyra.services import charts, history, reports, rerun, tracking, training
from classyra.storage import require_space

router = APIRouter(tags=["experiments"])


def _settings(request: Request):
    return request.app.state.settings


@router.get("/history")
def run_history(session: SessionDep, q: str | None = Query(None, max_length=200), state: str | None = None,
                task_type: str | None = None, modality: str | None = None, dataset_id: str | None = None,
                model_key: str | None = None, since: date | None = None, until: date | None = None,
                part: Literal["val", "test"] = "val", metric: str = "balanced_accuracy",
                minimum: float | None = None, sort: Literal[history.SORTS] = "created_at",
                descending: bool = True, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)) -> dict:
    return history.search(session, text=q, state=state, task_type=task_type, modality=modality,
                          dataset_id=dataset_id, model_key=model_key, since=since, until=until, part=part,
                          metric=metric, minimum=minimum, sort=sort, descending=descending, offset=offset, limit=limit)


@router.patch("/runs/{run_id}", status_code=204)
def update_run(run_id: str, body: RunUpdate, session: SessionDep) -> None:
    with session.begin():
        run = training.require_run(session, run_id)
        given = body.model_dump(exclude_unset=True)
        for key in ("name", "notes"):
            if key in given:
                setattr(run, key, (given[key] or "").strip() or None)
        if given.get("baseline") is not None:
            if given["baseline"]:  # one baseline for each dataset version and target
                target = (run.summary_json or {}).get("target")
                for other in session.scalars(select(models.ExperimentRun).where(
                        models.ExperimentRun.dataset_fingerprint == run.dataset_fingerprint,
                        models.ExperimentRun.is_baseline)):
                    if (other.summary_json or {}).get("target") == target:
                        other.is_baseline = False
            run.is_baseline = given["baseline"]


@router.patch("/experiments/{experiment_id}", status_code=204)
def update_experiment(experiment_id: str, body: ExperimentUpdate, session: SessionDep) -> None:
    with session.begin():
        experiment = session.get(models.Experiment, experiment_id)
        if experiment is None:
            raise AppError(404, "experiment_not_found", "No experiment has this ID.")
        given = body.model_dump(exclude_unset=True)
        if given.get("name"):
            experiment.name = given["name"].strip() or experiment.name
        if "objective" in given:
            experiment.question = (given["objective"] or "").strip() or None


@router.get("/runs/{run_id}/charts")
def run_charts(run_id: str, session: SessionDep, request: Request) -> list[dict]:
    """The saved chart data when its file is intact, otherwise rebuilt from the stored metrics."""
    run = training.require_run(session, run_id)
    saved = next((a for a in training.artifacts_of(session, run.id) if a.kind == "chart_data"), None)
    if saved:
        try:
            path, _ = tracking.open_artifact(session, _settings(request), run.id, saved.id)
            return json.loads(path.read_text(encoding="utf-8"))
        except AppError:
            pass
    return charts.build(run.metrics_json, run.test_json)


@router.get("/runs/{run_id}/artifacts")
def run_artifacts(run_id: str, session: SessionDep, request: Request) -> list[dict]:
    with session.begin():
        run = training.require_run(session, run_id)
        state = training.state_of(run, session.get(models.Task, run.task_id) if run.task_id else None)[0]
        has_log = any(a.kind == "log" for a in training.artifacts_of(session, run.id))
        if not has_log and state not in ("queued", "running", "cancelling"):
            # a stopped worker could not write its own, and older runs have none
            tracking.write_log(session, _settings(request).artifact_root, run)
            session.flush()
        return tracking.listing(session, _settings(request), run.id)


@router.get("/runs/{run_id}/artifacts/{artifact_id}", response_class=FileResponse)
def open_artifact(run_id: str, artifact_id: str, session: SessionDep, request: Request, inline: bool = False):
    path, record = tracking.open_artifact(session, _settings(request), run_id, artifact_id)
    shown = inline and record.kind in ("log", "report_html", "report_pdf")
    headers = {"X-Content-Type-Options": "nosniff"}
    if record.kind == "report_html":
        headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'"
    return FileResponse(path, filename=f"classyra-{run_id[:8]}-{path.name}", media_type=record.media_type,
                        content_disposition_type="inline" if shown else "attachment", headers=headers)


@router.get("/runs/{run_id}/rerun")
def check_rerun(run_id: str, session: SessionDep, request: Request) -> dict:
    return rerun.check(session, _settings(request), run_id)


@router.post("/runs/{run_id}/rerun", status_code=202)
def start_rerun(run_id: str, body: RerunRequest, session: SessionDep, request: Request) -> dict:
    require_space(_settings(request).artifact_root, 0, _settings(request).min_free_bytes)
    with session.begin():
        return rerun.create(session, _settings(request), run_id, body.name, body.notes, body.accept_changes)


@router.post("/runs/{run_id}/resume", status_code=202)
def resume_run(run_id: str, body: RerunRequest, session: SessionDep, request: Request) -> dict:
    require_space(_settings(request).artifact_root, 0, _settings(request).min_free_bytes)
    with session.begin():
        return rerun.create(session, _settings(request), run_id, body.name, body.notes, body.accept_changes,
                            resume=True)


@router.post("/runs/{run_id}/reports", status_code=201)
def create_report(run_id: str, body: ReportRequest, session: SessionDep, request: Request) -> list[dict]:
    require_space(_settings(request).report_root, 0, _settings(request).min_free_bytes)
    with session.begin():
        return reports.create(session, _settings(request).report_root, run_id, body.formats)


@router.get("/reports")
def list_reports(session: SessionDep, request: Request) -> list[dict]:
    return reports.listing(session, _settings(request).report_root)
