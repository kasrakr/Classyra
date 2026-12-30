"""Evaluation of finished runs, comparison and predictions."""

from typing import Literal

from fastapi import APIRouter, Query, Request, Response

from classyra.api.deps import SessionDep
from classyra.errors import AppError
from classyra.repositories.tasks import TaskRepository
from classyra.schemas.evaluation import AnalysisRequest, CompareRequest, ExplainRequest, PredictRequest
from classyra.services import evaluation, explanation, onnx_export, prediction

router = APIRouter(tags=["evaluation"])
Part = Literal["val", "test"]
Mode = Literal["default", "tuned", "custom"]


def _root(request: Request):
    return request.app.state.settings.artifact_root


@router.get("/runs/{run_id}/evaluation")
def read_evaluation(run_id: str, session: SessionDep, request: Request, part: Part = "val",
                    thresholds: Mode = "default", threshold: float | None = Query(None, ge=0, le=1)) -> dict:
    return evaluation.view(session, _root(request), run_id, part, thresholds, threshold)


@router.get("/runs/{run_id}/errors")
def read_errors(run_id: str, session: SessionDep, request: Request, part: Part = "val", thresholds: Mode = "default",
                threshold: float | None = Query(None, ge=0, le=1),
                show: Literal["errors", "correct", "all"] = "errors",
                true_class: str | None = None, predicted_class: str | None = None,
                order: Literal["most_confident", "least_confident", "row"] = "most_confident",
                offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)) -> dict:
    return evaluation.errors(session, _root(request), run_id, part, thresholds, threshold, show, true_class,
                             predicted_class, order, offset, limit)


@router.post("/runs/{run_id}/analyses", status_code=202)
def request_analysis(run_id: str, body: AnalysisRequest, session: SessionDep, request: Request) -> dict:
    with session.begin():
        evaluation._finished(session, run_id)
        task = TaskRepository(session).create(
            "run.analyze", {"run_id": run_id, "artifact_root": str(_root(request)), "what": body.what})
        return {"task_id": task.id}


@router.post("/comparisons")
def compare_runs(body: CompareRequest, session: SessionDep, request: Request) -> dict:
    return evaluation.compare(session, _root(request), body.run_ids, body.part, body.baseline_run_id)


@router.get("/runs/{run_id}/prediction-schema")
def prediction_schema(run_id: str, session: SessionDep, request: Request) -> dict:
    return prediction.schema(session, _root(request), run_id)


@router.post("/runs/{run_id}/predictions")
def predict(run_id: str, body: PredictRequest, session: SessionDep, request: Request) -> dict:
    return prediction.predict(session, _root(request), run_id, body.model_dump())


@router.post("/runs/{run_id}/explanations")
def explain(run_id: str, body: ExplainRequest, session: SessionDep, request: Request) -> dict:
    return explanation.explain(session, _root(request), run_id, body.model_dump())


@router.get("/runs/{run_id}/onnx")
def export_onnx(run_id: str, session: SessionDep, request: Request) -> Response:
    name, content = onnx_export.export(session, _root(request), run_id)
    return Response(content, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/runs/{run_id}/predictions/{prediction_id}/download")
def download(run_id: str, prediction_id: str, session: SessionDep, request: Request,
             format: Literal["csv", "json"] = "csv") -> Response:
    evaluation._finished(session, run_id)
    result = prediction.load(_root(request), run_id, prediction_id)
    if format == "json":
        import json

        content, media = json.dumps(result, ensure_ascii=False, indent=2), "application/json"
    else:
        content, media = prediction.as_csv(result), "text/csv; charset=utf-8"
    return Response(content, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="classyra-predictions-{prediction_id[:8]}.{format}"'})
