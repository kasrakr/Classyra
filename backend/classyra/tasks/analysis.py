"""Extra work on a finished run: per-row results, permutation importance and learning curves."""

from pathlib import Path

import numpy as np
from sklearn import metrics as sk

from classyra.db import models
from classyra.errors import AppError
from classyra.ml import store
from classyra.services import inference

IMPORTANCE_ROWS = 2000
IMPORTANCE_COLUMNS = 100
REPEATS = 5
FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
TRAIN_SCORE_ROWS = 2000


def _measure(multilabel: bool):
    if multilabel:
        return "f1_micro", lambda t, p: float(sk.f1_score(t, p, average="micro", zero_division=0))
    return "balanced_accuracy", lambda t, p: float(np.mean(sk.recall_score(t, p, labels=np.unique(t), average=None)))


def analyze(context, payload: dict) -> str:
    run_id, root, what = payload["run_id"], Path(payload["artifact_root"]), payload["what"]
    context.progress("Loading the saved model")
    with context.sessions() as session:
        run = session.get(models.ExperimentRun, run_id)
        model = inference.Model(session, run, root)
        found = model.open(session)
        rows = found.rows["val"]
        if not len(rows):
            raise AppError(409, "no_validation_part", "This needs a validation part; the test part is not used.")
        if what == "predictions":
            context.progress("Scoring the validation part")
            predicted, scores, probabilities = model.on_rows(found, rows, stop=context.check_cancelled)
            outputs = (found.data.samples["id"].to_numpy()[rows], found.y[rows], predicted, scores, probabilities)
            result = None
        elif what == "importance":
            result = _importance(context, model, found, rows)
        else:
            result = _learning_curve(context, model, found, rows, root)
    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        if run is None:
            raise AppError(404, "run_not_found", "The run was deleted.")
        if what == "predictions":
            store.save(session, root, run_id, "val", *outputs)
        else:
            run.metrics_json = run.metrics_json | {what: result}
    context.log(f"Finished: {what.replace('_', ' ')} from the validation part.")
    return run_id


def _importance(context, model, found, rows) -> dict:
    """How much the validation score drops when one column's values are shuffled."""
    if found.modality != "tabular":
        raise AppError(409, "not_supported", "Permutation importance is offered for table data only.")
    numeric, categorical = model.columns()
    columns = numeric + categorical
    if len(columns) > IMPORTANCE_COLUMNS:
        raise AppError(409, "not_supported",
                       f"Permutation importance is limited to {IMPORTANCE_COLUMNS} columns here.")
    rng = np.random.default_rng(found.seed)
    if len(rows) > IMPORTANCE_ROWS:
        rows = np.sort(rng.choice(rows, IMPORTANCE_ROWS, replace=False))
    frame, truth = found.frame.iloc[rows].reset_index(drop=True), found.y[rows]
    name, measure = _measure(model.multilabel)
    base = measure(truth, model.on_frame(frame)[0])
    items = []
    for number, column in enumerate(columns):
        context.check_cancelled()
        context.progress("Shuffling columns", number, len(columns), "columns")
        drops = []
        for _ in range(REPEATS):
            shuffled = frame.copy()
            shuffled[column] = frame[column].to_numpy()[rng.permutation(len(frame))]
            drops.append(base - measure(truth, model.on_frame(shuffled)[0]))
        items.append({"name": column, "mean": round(float(np.mean(drops)), 6), "std": round(float(np.std(drops)), 6)})
    return {"metric": name, "baseline": round(base, 6), "rows": int(len(rows)), "repeats": REPEATS,
            "items": sorted(items, key=lambda i: -i["mean"])}


def _learning_curve(context, model, found, rows, root: Path) -> dict:
    """The same model refitted on growing shares of the training rows. The saved model is not changed."""
    if model.deep:
        raise AppError(409, "not_supported",
                       "Learning curves would retrain a network several times, so they are offered for classical "
                       "models only. The loss and metric curves show how this run learned.")
    from classyra.ml import artifacts, problem
    from classyra.services import training

    files = {a.kind: a for a in training.artifacts_of(found.data.session, model.run.id)}
    params = artifacts.load(root, files["model"].rel_path, files["model"].sha256)["params"]
    name, measure = _measure(model.multilabel)
    order = np.random.default_rng(found.seed).permutation(found.rows["train"])
    points = []
    for number, fraction in enumerate(FRACTIONS):
        context.check_cancelled()
        context.progress("Fitting on part of the training rows", number, len(FRACTIONS), "fits")
        subset = np.sort(order[: max(1, round(fraction * len(order)))])
        point = {"rows": int(len(subset)), "train": None, "val": None, "reason": None}
        try:
            if not model.multilabel and len(np.unique(found.y[subset])) < 2:
                raise problem.refuse("Only one class in this share of the rows.")
            pipeline = found.fit(params, subset)
            seen = subset[:TRAIN_SCORE_ROWS]
            for key, chosen in (("train", seen), ("val", rows)):
                predicted = problem.predict(pipeline, found.inputs(chosen), len(found.classes), found.multilabel)[0]
                point[key] = round(measure(found.y[chosen], predicted), 6)
        except (AppError, ValueError) as error:
            point["reason"] = getattr(error, "detail", str(error))
        points.append(point)
    return {"metric": name, "points": points}
