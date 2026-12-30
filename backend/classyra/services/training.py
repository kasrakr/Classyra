"""Validates training requests, registers runs in Experiment Management and reads them back."""

import itertools
import os
import platform
import shutil
from pathlib import Path

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from classyra import __version__
from classyra.db import models
from classyra.domain.tasks import TERMINAL, TaskState
from classyra.errors import AppError
from classyra.dl import registry as architectures
from classyra.ml import features, problem, registry
from classyra.prep import catalog
from classyra.repositories.tasks import TaskRepository
from classyra.services import deep, tracking
from classyra.services.frames import Data

MAX_CANDIDATES = 60
CHECK_ROWS = 2000
SEARCH_METRICS = {"single": ("balanced_accuracy", "f1_macro", "accuracy"), "multi": ("f1_micro", "f1_macro")}


def candidates(model: registry.Model, base: dict, search: dict | None, seed: int) -> list[dict]:
    if not search:
        return [base]
    space = search.get("space") or {}
    if not space or any(not values for values in space.values()):
        raise problem.refuse("Give at least one value for each searched parameter.")
    names = list(space)
    total = int(np.prod([len(space[n]) for n in names], dtype=float))
    if total > 100_000:
        raise problem.refuse("The search space is too large.")
    grid = [dict(zip(names, values)) for values in itertools.product(*(space[n] for n in names))]
    if search["kind"] == "random" and len(grid) > search["n_iter"]:
        chosen = np.random.default_rng(seed).choice(len(grid), search["n_iter"], replace=False)
        grid = [grid[i] for i in sorted(chosen)]
    if len(grid) > MAX_CANDIDATES:
        raise problem.refuse(f"This search tries {len(grid)} candidates; the limit is {MAX_CANDIDATES}. "
                             "Use fewer values or a random search.")
    return [registry.resolve_params(model, base | item) for item in grid]


def prepare(session: Session, config: dict) -> tuple[problem.Problem, list[dict]]:
    """Everything that can be refused before a run exists."""
    data = Data(session, config["dataset_id"])
    found = problem.Problem(data, config["split_id"], config)
    tried = candidates(found.model, found.params, config.get("search"), found.seed)
    search = config.get("search")
    if config.get("cross_validate") and not found.folds:
        raise problem.refuse("This split has no cross-validation folds. Make a split with folds, or turn it off.")
    if search:
        if not found.folds and not len(found.rows["val"]):
            raise problem.refuse("A search needs a validation part or cross-validation folds to compare candidates. "
                                 "The test part is never used for that.")
        allowed = SEARCH_METRICS["multi" if found.multilabel else "single"]
        if search["metric"] not in allowed:
            raise problem.refuse(f"For this task the search can be ranked by {', '.join(allowed)}.")
    return found, tried


def check(session: Session, config: dict) -> dict:
    """The review step: what the run would do, or why it cannot start."""
    if config["model_key"] in architectures.MODELS:
        return deep.check(session, config)
    if config.get("training"):
        raise AppError(422, "incompatible", "Epochs and optimizer settings apply to deep-learning models only.")
    try:
        found, tried = prepare(session, config)
        summary = found.describe()
        width, lowest = _probe(found)
    except AppError as error:
        if error.status == 404:
            raise
        return {"ok": False, "problems": [error.detail], "warnings": [], "summary": None}
    except ValueError as error:
        return {"ok": False, "problems": [f"The preprocessing cannot be fitted: {error}"], "warnings": [], "summary": None}
    problems = []
    if found.model.needs_non_negative and lowest is not None and lowest < 0:
        problems.append(f"{found.model.name} needs non-negative features, but this preprocessing produces negative "
                        "values. Use min-max scaling or turn scaling off.")
    folds = len(found.folds)
    selection = (folds or 1) * len(tried) if config.get("search") else 0
    cross = folds if config.get("cross_validate") and not config.get("search") else 0
    train_rows = summary["parts"]["train"]
    memory = None if width is None else int(train_rows * width * 8)
    warnings = list(found.warnings)
    if found.model.needs_dense and found.modality == "text" and memory and memory > 1024**3:
        warnings.append(f"The dense matrix needs about {memory / 1024**3:.1f} GB.")
    if config.get("search") and not folds:
        warnings.append("Candidates are compared on the validation part, so the chosen one's validation score "
                        "is optimistic. Judge it on the test part.")
    if found.limited_from:
        warnings.append(f"Training uses a random {train_rows:,} of {found.limited_from:,} rows.")
    if not summary["parts"]["test"]:
        warnings.append("This split has no test part, so the model cannot get a final evaluation.")
    return {
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
        "summary": summary | {
            "model": found.model.name, "params": found.params, "candidates": len(tried),
            "fits": selection + cross + 1, "features": width, "dense_bytes": memory,
            "cpu_count": os.cpu_count(), "imbalance": found.imbalance, "seed": found.seed,
        },
    }


def _probe(found: problem.Problem) -> tuple[int | None, float | None]:
    """(number of features, lowest value) after preprocessing, from a sample of training rows."""
    if found.modality == "image":
        negative = found.scaling == "standard" or (found.scaling == "none" and found.representation == "pixels"
                                                   and found.normalization["method"] != "scale")
        return features.width(found.representation), -1.0 if negative else 0.0
    rows = found.rows["train"]
    if len(rows) > CHECK_ROWS:
        rows = np.sort(np.random.default_rng(found.seed).choice(rows, CHECK_ROWS, replace=False))
    head = found.estimator(found.params)[:-1]
    X = found.inputs(rows)
    if not head.steps:
        return None, None
    y = found.y[rows]
    if "select" in head.named_steps:
        k = head.named_steps["select"].k
        width = head.named_steps["columns"].fit_transform(X, y).shape[1]
        if k > width:
            head.named_steps["select"].set_params(k="all")
    matrix = head.fit_transform(X, y)
    return int(matrix.shape[1]), float(matrix.min())


def environment() -> dict:
    import joblib
    import lightgbm
    import numpy
    import sklearn
    import xgboost

    from importlib.metadata import version

    return {**{name: version(name) for name in ("pandas", "scipy", "pyarrow", "pillow")},
            "classyra": __version__, "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__, "numpy": numpy.__version__, "joblib": joblib.__version__, "os": f"{platform.system()} {platform.release()}",
            "cpu_count": os.cpu_count(), **tracking.hardware()}


def create_run(session: Session, config: dict, artifact_root: Path) -> tuple[models.ExperimentRun, models.Task]:
    """Registers the experiment and run together with the task, so no training goes untracked."""
    result = check(session, config)
    if not result["ok"]:
        raise AppError(422, "incompatible", " ".join(result["problems"]))
    data = Data(session, config["dataset_id"])
    split = session.get(models.SplitSet, config["split_id"])
    model = architectures.MODELS.get(config["model_key"]) or registry.require(config["model_key"])

    if config.get("experiment_id"):
        experiment = session.get(models.Experiment, config["experiment_id"])
        if experiment is None:
            raise AppError(404, "experiment_not_found", "No experiment has this ID.")
        if experiment.version_id != data.version.id or experiment.split_set_id != split.id:
            raise AppError(422, "experiment_mismatch",
                           "An experiment holds runs of one dataset and one split. Start a new experiment.")
    else:
        name = (config.get("experiment_name") or "").strip() or f"{data.dataset.name} · {result['summary']['target']}"
        experiment = session.scalar(select(models.Experiment).where(
            models.Experiment.split_set_id == split.id, models.Experiment.name == name))
        if experiment is None:
            experiment = models.Experiment(
                name=name, version_id=data.version.id, split_set_id=split.id,
                question=(config.get("objective") or "").strip() or None,
                intent_json={"model_family": "deep" if model.key in architectures.MODELS else "classical",
                             "model_key": model.key, "params": result["summary"]["params"]},
                task_json={"target": result["summary"]["target"], "task_type": result["summary"]["task"]})
            session.add(experiment)
            session.flush()

    if config.get("parent_run_id") and session.get(models.ExperimentRun, config["parent_run_id"]) is None:
        raise AppError(404, "run_not_found", "The run to repeat no longer exists.")
    number = (session.scalar(select(func.max(models.ExperimentRun.number))
                             .where(models.ExperimentRun.experiment_id == experiment.id)) or 0) + 1
    stored = {k: v for k, v in config.items() if k not in ("experiment_id", "experiment_name", "run_name", "notes", "objective")}
    stored["steps"] = catalog.resolve(result["summary"]["modality"], config.get("steps") or [])
    stored["params"] = result["summary"]["params"]
    env = environment()
    if model.key in architectures.MODELS:
        stored["training"] = {k: v for k, v in result["summary"]["training"].items() if k != "seed"}
        env |= deep.versions()
    run = models.ExperimentRun(
        experiment_id=experiment.id, number=number, parent_run_id=config.get("parent_run_id"), state="queued",
        config_json=stored, seed=result["summary"]["seed"], model_key=model.key, model_version=model.version,
        dataset_fingerprint=data.version.fingerprint, split_fingerprint=split.fingerprint,
        summary_json=result["summary"], warnings_json=result["warnings"], env_json=env,
        name=(config.get("run_name") or "").strip() or None, notes=(config.get("notes") or "").strip() or None,
        provenance_json=tracking.provenance(session, data, split, model))
    session.add(run)
    session.flush()
    task = TaskRepository(session).create("run.train", {"run_id": run.id, "artifact_root": str(artifact_root)})
    run.task_id = task.id
    return run, task


def require_run(session: Session, run_id: str) -> models.ExperimentRun:
    run = session.get(models.ExperimentRun, run_id)
    if run is None:
        raise AppError(404, "run_not_found", "No run has this ID.")
    return run


def state_of(run: models.ExperimentRun, task: models.Task | None) -> tuple[str, dict | None]:
    """A worker that was stopped cannot record its own end; the task table did."""
    if run.state in ("queued", "running") and task is not None:
        if task.state in TERMINAL and task.state != TaskState.succeeded:
            return task.state, task.error_json
        if task.state == TaskState.cancelling:
            return "cancelling", None
    return run.state, run.error_json


def artifact_of(session: Session, run_id: str) -> models.ArtifactReference | None:
    a = models.ArtifactReference
    return session.scalar(select(a).where(a.owner_type == "run", a.owner_id == run_id, a.kind == "model"))


def artifacts_of(session: Session, run_id: str) -> list[models.ArtifactReference]:
    a = models.ArtifactReference
    return list(session.scalars(select(a).where(a.owner_type == "run", a.owner_id == run_id)))


def model_name(key: str) -> str:
    found = registry.MODELS.get(key) or architectures.MODELS.get(key)
    return found.name if found else key


def telemetry(session: Session, task_id: str) -> dict:
    """What a deep run has reported so far: finished epochs, recent steps and the current phase."""
    e = models.TaskEvent
    epochs, steps, now = [], [], None
    for event in session.scalars(select(e).where(e.task_id == task_id, e.type == "metric").order_by(e.seq)):
        item = event.data_json
        if item["kind"] == "epoch":
            epochs.append(item)
        else:
            now = item
            if item["kind"] == "step":
                steps.append(item)
    return {"epochs": epochs, "steps": steps[-300:], "current": now}


def run_view(session: Session, run: models.ExperimentRun, detail: bool = True) -> dict:
    task = session.get(models.Task, run.task_id) if run.task_id else None
    state, error = state_of(run, task)
    experiment = session.get(models.Experiment, run.experiment_id)
    validation = (run.metrics_json or {}).get("val")
    cross = (run.metrics_json or {}).get("cross_validation")
    result = {
        "id": run.id, "number": run.number, "experiment_id": experiment.id, "experiment_name": experiment.name,
        "model_key": run.model_key, "model_name": model_name(run.model_key),
        "state": state, "seed": run.seed, "name": run.name, "baseline": run.is_baseline, "created_at": run.created_at, "started_at": run.started_at,
        "finished_at": run.finished_at,
        "headline": _headline(validation, cross, run.test_json),
        "imported": "imported" in (run.provenance_json or {}),
    }
    if not detail:
        return result
    logs = []
    evaluating = None
    events = models.TaskEvent
    task_ids = [run.task_id, run.evaluation_task_id]
    for event in session.scalars(select(events).where(events.task_id.in_([t for t in task_ids if t]), events.type == "log")
                                 .order_by(events.created_at, events.seq)):
        logs.append({"at": event.created_at, "message": event.data_json["message"]})
    if run.evaluation_task_id:
        other = session.get(models.Task, run.evaluation_task_id)
        evaluating = {"state": other.state, "error": other.error_json}
    if not logs:  # an imported run has no task events; its log came with the archive
        logs = ((run.provenance_json or {}).get("imported") or {}).get("logs", [])
    artifact = artifact_of(session, run.id)
    dataset = session.get(models.Dataset, session.get(models.DatasetVersion, experiment.version_id).dataset_id)
    split = session.get(models.SplitSet, experiment.split_set_id) if experiment.split_set_id else None
    progress = None
    if task is not None:
        progress = {"stage": task.stage, "current": task.current, "total": task.total, "unit": task.unit}
    engine = "deep" if run.model_key in architectures.MODELS else "classical"
    return result | {
        "engine": engine,
        "telemetry": telemetry(session, run.task_id) if engine == "deep" and run.task_id else None,
        "files": sorted(a.kind for a in artifacts_of(session, run.id) if a.kind in ("model", "checkpoint", "best_checkpoint", "preprocessor")),
        "resume_from": run.config_json.get("resume_from"),
        "notes": run.notes, "provenance": tracking.provenance_of(session, run),
        "duration_seconds": tracking.duration(run, task),
        "task_id": run.task_id, "progress": progress, "error": error, "logs": logs[-200:],
        "dataset": {"id": dataset.id, "name": dataset.name},
        "split": {"id": split.id, "name": split.name} if split else None,
        "parent_run_id": run.parent_run_id, "config": run.config_json, "summary": run.summary_json,
        "warnings": run.warnings_json or [], "environment": run.env_json,
        "metrics": run.metrics_json, "test": run.test_json, "test_evaluation_count": run.test_evaluation_count,
        "evaluating": evaluating,
        "artifact": {"sha256": artifact.sha256, "size_bytes": artifact.size_bytes} if artifact else None,
    }


def _headline(validation, cross, test) -> list[dict]:
    """The few numbers shown in run lists, each saying which rows it came from."""
    result = []
    for label, report in (("validation", validation), ("test", test)):
        if not report:
            continue
        for metric in report["metrics"]:
            if metric["name"] in ("balanced_accuracy", "accuracy", "f1_micro", "f1_macro") and metric["value"] is not None:
                result.append({"rows": label, "name": metric["name"], "value": metric["value"]})
    if cross:
        result += [{"rows": f"{cross['folds']}-fold", "name": n, "value": v["mean"]}
                   for n, v in cross["summary"].items() if n in ("balanced_accuracy", "f1_micro")]
    return result


def request_evaluation(session: Session, run_id: str, artifact_root: Path) -> models.Task:
    run = require_run(session, run_id)
    task = session.get(models.Task, run.task_id) if run.task_id else None
    if state_of(run, task)[0] != "succeeded":
        raise AppError(409, "run_not_finished", "Only a finished run can be evaluated.")
    if not (run.summary_json or {}).get("parts", {}).get("test"):
        raise AppError(409, "no_test_part", "This run's split has no test part.")
    if run.evaluation_task_id:
        previous = session.get(models.Task, run.evaluation_task_id)
        if previous.state not in TERMINAL:
            raise AppError(409, "evaluation_running", "This run is already being evaluated.")
    if artifact_of(session, run.id) is None:
        raise AppError(409, "artifact_missing", "This run has no saved model, so it cannot be scored again."
                       + (" Imported runs come without model files." if "imported" in (run.provenance_json or {}) else ""))
    created = TaskRepository(session).create("run.evaluate", {"run_id": run.id, "artifact_root": str(artifact_root)})
    run.evaluation_task_id = created.id
    return created


def delete_experiment(session: Session, experiment_id: str, artifact_root: Path, report_root: Path) -> None:
    experiment = session.get(models.Experiment, experiment_id)
    if experiment is None:
        raise AppError(404, "experiment_not_found", "No experiment has this ID.")
    runs = list(session.scalars(select(models.ExperimentRun).where(models.ExperimentRun.experiment_id == experiment_id)))
    for run in runs:
        for task_id in (run.task_id, run.evaluation_task_id):
            task = session.get(models.Task, task_id) if task_id else None
            if task is not None and task.state not in TERMINAL:
                raise AppError(409, "run_active", "A run of this experiment is still working. Cancel it first.")
    folders = []
    for run in runs:
        for artifact in artifacts_of(session, run.id):
            session.delete(artifact)
        folders += [artifact_root / "runs" / run.id, report_root / run.id]
        run.parent_run_id = None
    session.flush()
    # A run elsewhere may point back to one of these.
    ids = [r.id for r in runs]
    for other in session.scalars(select(models.ExperimentRun).where(models.ExperimentRun.parent_run_id.in_(ids))):
        other.parent_run_id = None
    session.flush()
    for run in runs:
        session.delete(run)
    session.flush()
    session.delete(experiment)
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)
