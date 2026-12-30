"""Statistics, splits and preprocessing."""

import numpy as np
from fastapi import APIRouter, Response
from sqlalchemy import select

from classyra.analysis import columns, distributions, fitting, gof
from classyra.api.deps import SessionDep
from classyra.db import models
from classyra.errors import AppError
from classyra.prep import catalog
from classyra.schemas import analysis as schema
from classyra.services import datasets, preprocessing, splits
from classyra.services.frames import Data

router = APIRouter(tags=["analysis"])


def _checked(function, *args, **kwargs):
    try:
        return columns.json_safe(function(*args, **kwargs))
    except (distributions.BadParameters, fitting.CannotFit) as error:
        raise AppError(422, "bad_parameters", str(error)) from error


@router.get("/analysis/distributions")
def distribution_catalog() -> list[dict]:
    return distributions.catalog()


@router.post("/analysis/distributions/curves")
def curves(body: schema.CurvesRequest) -> dict:
    """Several distributions share one x range so that they can be compared."""
    resolved = [_checked(lambda i: distributions.resolve(i.key, i.params), item) for item in body.items]
    if len({spec.discrete for spec, _, _ in resolved}) > 1:
        raise AppError(422, "mixed_kinds", "Compare discrete with discrete, or continuous with continuous.")
    ranges = [distributions.support_range(dist, spec.discrete) for spec, _, dist in resolved]
    window = (min(r[0] for r in ranges), max(r[1] for r in ranges))
    return {"curves": [_checked(distributions.curve, item.key, item.params, window) for item in body.items]}


@router.post("/analysis/distributions/interval")
def interval(body: schema.IntervalRequest) -> dict:
    return {"probability": _checked(distributions.interval, body.key, body.params, body.low, body.high)}


@router.post("/analysis/distributions/sample")
def draw(body: schema.SampleRequest) -> dict:
    return _checked(distributions.sample, body.key, body.params, body.size, body.seed)


def _series(data: Data, body: schema.Rows):
    variables = data.variables()
    if body.variable not in variables:
        raise AppError(422, "unknown_variable", f"This dataset has no variable called {body.variable}.")
    kind, series = variables[body.variable]
    if body.split_id:
        series = series.iloc[splits.positions(data, body.split_id, body.part)]
    return kind, series


@router.get("/datasets/{dataset_id}/variables")
def variables(dataset_id: str, session: SessionDep) -> list[dict]:
    return [{"name": name, "kind": kind} for name, (kind, _) in Data(session, dataset_id).variables().items()]


@router.post("/datasets/{dataset_id}/statistics")
def statistics(dataset_id: str, body: schema.Rows, session: SessionDep) -> dict:
    kind, series = _series(Data(session, dataset_id), body)
    if kind == "categorical":
        return columns.describe_categorical(series)
    result = columns.describe_numeric(series)
    result["kde"] = columns.kde(series)
    values = columns.clean(series)
    result["fits"] = [
        {"key": key, "name": distributions.SPECS[key].name,
         # Binomial stays selectable: the user supplies the number of trials.
         "unsuitable": fitting.unsuitable(key, values, int(values.max()) if key == "binomial" and len(values) else None)}
        for key in fitting.FITTABLE
    ]
    return columns.json_safe(result)


def _numbers(data: Data, body: schema.Rows):
    kind, series = _series(data, body)
    if kind != "numeric":
        raise AppError(422, "not_numeric", "Distributions are fitted to numeric columns only.")
    return series


@router.post("/datasets/{dataset_id}/fit")
def fit(dataset_id: str, body: schema.FitRequest, session: SessionDep) -> dict:
    series = _numbers(Data(session, dataset_id), body)
    values = columns.clean(series)
    result = _checked(fitting.fit, body.key, values, body.trials)
    spec = distributions.SPECS[body.key]
    window = (float(values.min()), float(values.max()))
    result["curve"] = _checked(distributions.curve, body.key, result["params"], window)
    result["qq"] = _checked(columns.qq, series, body.key, result["params"])
    result["n"] = int(len(values))
    result["discrete"] = spec.discrete
    return result


@router.post("/datasets/{dataset_id}/gof")
def goodness_of_fit(dataset_id: str, body: schema.GofRequest, session: SessionDep) -> dict:
    values = columns.clean(_numbers(Data(session, dataset_id), body))
    if not len(values):
        raise AppError(422, "no_values", "There are no numbers to test.")
    return _checked(gof.run, np.asarray(values), body.key, body.params, body.trials, body.seed)


# --- splits ---


def _split(row: models.SplitSet) -> dict:
    return {"id": row.id, "name": row.name, "config": row.config_json, "summary": row.summary_json,
            "fingerprint": row.fingerprint, "created_at": row.created_at}


@router.get("/datasets/{dataset_id}/splits")
def list_splits(dataset_id: str, session: SessionDep) -> list[dict]:
    _, version = datasets.require(session, dataset_id)
    return [_split(row) for row in splits.listing(session, version.id)]


@router.post("/datasets/{dataset_id}/splits", status_code=201)
def create_split(dataset_id: str, body: schema.SplitRequest, session: SessionDep) -> dict:
    with session.begin():
        config = body.model_dump(exclude={"name"})
        row = splits.create(session, dataset_id, body.name.strip() or "Split", config)
        session.flush()
        return _split(row)


@router.delete("/splits/{split_id}", status_code=204, response_class=Response)
def delete_split(split_id: str, session: SessionDep):
    with session.begin():
        row = session.get(models.SplitSet, split_id)
        if row is None:
            raise AppError(404, "split_not_found", "No split has this ID.")
        used = select(models.Experiment.name).where(models.Experiment.split_set_id == split_id).limit(1)
        if name := session.scalar(used):
            raise AppError(409, "split_in_use", f"Experiment “{name}” uses this split. Delete that experiment first.")
        session.delete(row)
    return Response(status_code=204)


# --- preprocessing ---


def _config(row: models.PreprocessingConfig) -> dict:
    return {"id": row.id, "name": row.name, "modality": row.modality, "steps": row.steps_json,
            "updated_at": row.updated_at}


@router.get("/preprocessing/steps/{modality}")
def step_catalog(modality: str) -> list[dict]:
    if modality not in catalog.STEPS:
        raise AppError(404, "unknown_modality", "There is no pipeline for this modality.")
    return catalog.STEPS[modality]


@router.get("/preprocessing/configs")
def list_configs(session: SessionDep) -> list[dict]:
    query = select(models.PreprocessingConfig).order_by(models.PreprocessingConfig.name)
    return [_config(row) for row in session.scalars(query)]


@router.put("/preprocessing/configs")
def save_config(body: schema.ConfigRequest, session: SessionDep) -> dict:
    """Saving under an existing name replaces that configuration."""
    name = body.name.strip()
    if not name:
        raise AppError(422, "blank_name", "The name is blank.")
    steps = catalog.resolve(body.modality, [s.model_dump() for s in body.steps])
    with session.begin():
        query = select(models.PreprocessingConfig).where(models.PreprocessingConfig.name == name)
        row = session.scalars(query).first()
        if row is None:
            row = models.PreprocessingConfig(name=name, modality=body.modality, steps_json=steps)
            session.add(row)
        elif row.modality != body.modality:
            raise AppError(409, "name_taken", f"“{name}” is a {row.modality} configuration. Choose another name.")
        else:
            row.steps_json = steps
        session.flush()
        return _config(row)


@router.delete("/preprocessing/configs/{config_id}", status_code=204, response_class=Response)
def delete_config(config_id: str, session: SessionDep):
    with session.begin():
        row = session.get(models.PreprocessingConfig, config_id)
        if row is None:
            raise AppError(404, "config_not_found", "No configuration has this ID.")
        session.delete(row)
    return Response(status_code=204)


@router.post("/datasets/{dataset_id}/preprocessing/preview")
def preview_preprocessing(dataset_id: str, body: schema.PrepPreviewRequest, session: SessionDep) -> dict:
    data = Data(session, dataset_id)
    return columns.json_safe(
        preprocessing.preview(data, body.split_id, [s.model_dump() for s in body.steps], body.offset)
    )
