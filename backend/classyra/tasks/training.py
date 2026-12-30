"""Worker-side training and final evaluation. Each takes (context, payload)."""

import logging
import shutil
import time
import uuid
from pathlib import Path

import joblib
import numpy as np

from classyra.db import models
from classyra.db.base import utcnow
from classyra.dl import registry as architectures
from classyra import storage
from classyra.errors import AppError
from classyra.ml import artifacts, metrics, problem, store
from classyra.services import tracking, training
from classyra.tasks import deep
from classyra.services.frames import Data

log = logging.getLogger("classyra.training")
TRAIN_REPORT_ROWS = 5000


def _update(context, run_id: str, **values) -> None:
    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        for key, value in values.items():
            setattr(run, key, value)


def _results(found, pipeline, positions, on_progress=None):
    """The report for some rows and what the model said about each of them."""
    X = found.inputs(positions, on_progress)
    predicted, scores, probabilities = problem.predict(pipeline, X, len(found.classes), found.multilabel)
    truth = found.y[positions]
    if found.multilabel:
        report = metrics.multi_label(truth, predicted, scores, found.classes, probabilities=probabilities)
    else:
        report = metrics.single_label(truth, predicted, scores, probabilities, found.classes, found.positive)
    ids = found.data.samples["id"].to_numpy()[positions]
    return report, (ids, truth, predicted, scores, probabilities)


def _inference_timing(found, pipeline, positions) -> dict:
    """Time the saved pipeline needs for prediction alone; inputs are prepared before the clock starts."""
    X = found.inputs(positions)
    started = time.perf_counter()
    problem.predict(pipeline, X, len(found.classes), found.multilabel)
    seconds = time.perf_counter() - started
    return {"samples": int(len(positions)), "seconds": round(seconds, 4),
            "ms_per_sample": round(1000 * seconds / max(len(positions), 1), 4)}


def _score(found, pipeline, positions, on_progress=None) -> dict:
    return _results(found, pipeline, positions, on_progress)[0]


def _cross_validate(context, found, params, label: str) -> list[dict]:
    """Every fold refits preprocessing and model on the other folds only."""
    reports = []
    everything = np.concatenate(found.folds)
    for number, held in enumerate(found.folds, 1):
        context.check_cancelled()
        context.progress(f"{label}: fold {number}", number - 1, len(found.folds), "folds")
        pipeline = found.fit(params, np.setdiff1d(everything, held))
        reports.append(_score(found, pipeline, held))
    return reports


def _summary(reports: list[dict]) -> dict:
    result = {}
    for item in reports[0]["metrics"]:
        values = [metrics.pick(r, item["name"]) for r in reports]
        if all(v is not None for v in values):
            result[item["name"]] = {"mean": round(float(np.mean(values)), 6), "std": round(float(np.std(values)), 6),
                                    "folds": values}
    return result


def _failure(context, run_id: str, error: Exception) -> None:
    trace_id = uuid.uuid4().hex[:12]
    log.exception("run failed", extra={"trace_id": trace_id, "run_id": run_id, "task_id": context.task_id})
    if isinstance(error, AppError):
        detail = error.detail
    else:
        detail = storage.explain(error) or f"{type(error).__name__}: {error}"
    context.log(f"Failed (trace {trace_id}): {detail}")
    _update(context, run_id, state="failed", finished_at=utcnow(),
            error_json={"code": "training_failed", "detail": detail, "trace_id": trace_id})


def _is_deep(context, run_id: str) -> bool:
    with context.sessions() as session:
        return session.get(models.ExperimentRun, run_id).model_key in architectures.MODELS


def _keep_checkpoints(context, root: Path, run_id: str) -> bool:
    """An unfinished deep run keeps its folder only if it has a checkpoint to resume from."""
    with context.sessions.begin() as session:
        records = training.artifacts_of(session, run_id)
        if any(r.kind == "checkpoint" for r in records):
            return True
        for record in records:
            session.delete(record)
    shutil.rmtree(root / "runs" / run_id, ignore_errors=True)
    return False


def train(context, payload: dict) -> str:
    from classyra.tasks.registry import Cancelled

    run_id, root = payload["run_id"], Path(payload["artifact_root"])
    is_deep = _is_deep(context, run_id)
    try:
        (deep.train if is_deep else _train)(context, run_id, root)
    except Cancelled:
        kept = is_deep and _keep_checkpoints(context, root, run_id)
        context.log("Cancelled. The last finished epoch is kept, so the run can be resumed." if kept
                    else "Cancelled. No model was saved.")
        _update(context, run_id, state="cancelled", finished_at=utcnow())
        raise
    except Exception as error:
        if is_deep:
            _keep_checkpoints(context, root, run_id)
        _failure(context, run_id, error)
        raise
    finally:
        # A record of what happened, whatever the outcome. It never changes the outcome.
        tracking.finalize(context.sessions, root, run_id)
    return run_id


def _train(context, run_id: str, root: Path) -> None:
    with context.sessions() as session:
        run = session.get(models.ExperimentRun, run_id)
        config, fingerprint = run.config_json, run.dataset_fingerprint
        split_fingerprint = run.split_fingerprint
    _update(context, run_id, state="running", started_at=utcnow())
    context.progress("Preparing data")
    with context.sessions() as session:
        found, tried = training.prepare(session, config)
        if found.data.version.fingerprint != fingerprint or found.split.fingerprint != split_fingerprint:
            raise AppError(409, "data_changed", "The dataset or split changed after the run was registered.")
        context.log(f"{found.model.name}: {found.task} classification of “{found.field}”, "
                    f"{len(found.rows['train']):,} training rows, seed {found.seed}.")

        def read(current, total):
            context.check_cancelled()
            context.progress("Reading images", current, total, "images")

        result: dict = {}
        params = found.params
        search = config.get("search")
        if found.modality == "image":
            every = np.concatenate([found.rows["train"], found.rows["val"]])
            found.image_features(np.sort(every), on_progress=read)
            context.log(f"Features: {found.describe()['representation']}.")

        if search:
            metric, rows = search["metric"], []
            for number, candidate in enumerate(tried, 1):
                context.check_cancelled()
                searched = {k: candidate[k] for k in search["space"]}
                context.progress("Searching", number - 1, len(tried), "candidates")
                if found.folds:
                    reports = _cross_validate(context, found, candidate, f"Candidate {number}/{len(tried)}")
                else:
                    reports = [_score(found, found.fit(candidate, found.rows["train"]), found.rows["val"])]
                values = [metrics.pick(r, metric) for r in reports]
                score = None if any(v is None for v in values) else float(np.mean(values))
                rows.append({"params": searched, "score": score,
                             "std": float(np.std(values)) if score is not None and len(values) > 1 else None})
                context.log(f"Candidate {number}/{len(tried)} {searched}: {metric} "
                            f"{'not defined' if score is None else f'{score:.4f}'}")
            scored = [i for i, r in enumerate(rows) if r["score"] is not None]
            if not scored:
                raise problem.refuse(f"No candidate has a defined {metric}.")
            best = max(scored, key=lambda i: rows[i]["score"])
            params = tried[best]
            result["search"] = {"kind": search["kind"], "metric": metric, "space": search["space"],
                                "compared_on": f"{len(found.folds)}-fold cross-validation" if found.folds else "validation",
                                "candidates": rows, "selected": best}
            context.log(f"Selected {rows[best]['params']}.")
        elif config.get("cross_validate"):
            reports = _cross_validate(context, found, params, "Cross-validation")
            result["cross_validation"] = {"folds": len(reports), "summary": _summary(reports)}
            context.log(f"Cross-validation finished over {len(reports)} folds.")

        context.check_cancelled()
        context.progress("Fitting the final model on the training part")
        fit_started = time.perf_counter()
        pipeline = found.fit(params, found.rows["train"], log=context.log)
        fit_seconds = time.perf_counter() - fit_started
        context.check_cancelled()
        model = pipeline.named_steps["model"]
        iterations = getattr(model, "n_iter_", None)
        if isinstance(params.get("max_iter"), int) and iterations is not None and found.model.key != "hist_gradient_boosting":
            if np.max(iterations) >= params["max_iter"]:
                context.log("The solver reached its iteration limit before converging. Raise it or scale the features.")

        context.progress("Measuring")
        sample = found.rows["train"]
        if len(sample) > TRAIN_REPORT_ROWS:
            sample = np.sort(np.random.default_rng(found.seed).choice(sample, TRAIN_REPORT_ROWS, replace=False))
        result["train"] = _score(found, pipeline, sample)
        validation = None
        if len(found.rows["val"]):
            result["val"], validation = _results(found, pipeline, found.rows["val"])
        result["timing"] = {"fit_seconds": round(fit_seconds, 4)}
        if len(found.rows["val"]):
            result["timing"]["validation"] = _inference_timing(found, pipeline, found.rows["val"])
        result["final_params"] = params

        context.progress("Saving the model")
        bundle = {
            "pipeline": pipeline, "classes": found.classes, "task": found.task, "positive": found.positive,
            "modality": found.modality, "params": params, "config": config, "environment": training.environment(),
            "normalization": getattr(found, "normalization", None),
        }
        rel_path, digest, size = artifacts.save(bundle, root, run_id)
        try:
            reloaded = artifacts.load(root, rel_path, digest)["pipeline"]
            probe = found.rows["train"][:50]
            X = found.inputs(probe)
            same = np.array_equal(
                problem.predict(pipeline, X, len(found.classes), found.multilabel)[0],
                problem.predict(reloaded, X, len(found.classes), found.multilabel)[0])
            if not same:
                raise AppError(500, "artifact_mismatch", "The reloaded model does not reproduce its predictions.")
            context.check_cancelled()
        except BaseException:
            (root / rel_path).unlink(missing_ok=True)
            raise
        context.log(f"Saved the model ({size:,} bytes) and reloaded it: predictions match.")
        preprocessor = None
        if len(pipeline.steps) > 1:  # the fitted steps in front of the classifier, also inside model.joblib
            path = root / "runs" / run_id / "preprocessor.joblib"
            joblib.dump(pipeline[:-1], path, compress=3)
            preprocessor = models.ArtifactReference(
                owner_type="run", owner_id=run_id, kind="preprocessor", rel_path=path.relative_to(root).as_posix(),
                sha256=artifacts.sha256(path), size_bytes=path.stat().st_size, media_type="application/octet-stream")

    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        session.add(models.ArtifactReference(owner_type="run", owner_id=run_id, kind="model", rel_path=rel_path,
                                             sha256=digest, size_bytes=size, media_type="application/octet-stream"))
        if preprocessor:
            session.add(preprocessor)
        if validation:
            store.save(session, root, run_id, "val", *validation)
        run.env_json = run.env_json | {"peak_memory_bytes": tracking.peak_memory(),
                                       "deterministic": {"random_state": found.seed, "numpy_generator": found.seed}}
        run.metrics_json = result
        run.state, run.finished_at = "succeeded", utcnow()


def evaluate(context, payload: dict) -> str:
    """Scores the saved model on the held-out test rows. Nothing is fitted or chosen here."""
    run_id, root = payload["run_id"], Path(payload["artifact_root"])
    if _is_deep(context, run_id):
        deep.evaluate(context, run_id, root)
        tracking.finalize(context.sessions, root, run_id)
        return run_id
    context.progress("Loading the saved model")
    with context.sessions() as session:
        run = session.get(models.ExperimentRun, run_id)
        artifact = training.artifact_of(session, run_id)
        if artifact is None:
            raise AppError(409, "artifact_missing", "This run has no saved model.")
        bundle = artifacts.load(root, artifact.rel_path, artifact.sha256)
        config = run.config_json
        data = Data(session, config["dataset_id"])
        found = problem.Problem(data, config["split_id"], config, statistics=bundle["normalization"])
        if data.version.fingerprint != run.dataset_fingerprint or found.split.fingerprint != run.split_fingerprint:
            raise AppError(409, "data_changed", "The dataset or split is not the one this model was trained with.")
        if found.classes != bundle["classes"]:
            raise AppError(409, "data_changed", "The classes differ from the ones this model knows.")

        def read(current, total):
            context.check_cancelled()
            context.progress("Reading test images", current, total, "images")

        context.check_cancelled()
        context.progress("Scoring the test part")
        timing = _inference_timing(found, bundle["pipeline"], found.rows["test"])
        report, outputs = _results(found, bundle["pipeline"], found.rows["test"],
                                   read if found.modality == "image" else None)
    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        store.save(session, root, run_id, "test", *outputs)
        run.test_json = report
        run.metrics_json = run.metrics_json | {"timing": run.metrics_json.get("timing", {}) | {"test": timing}}
        run.test_evaluation_count += 1
        count = run.test_evaluation_count
    context.log(f"Evaluated the reloaded model on {report['samples']:,} test rows (evaluation {count}).")
    tracking.finalize(context.sessions, root, run_id)
    return run_id
