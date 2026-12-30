"""Reads what a finished run really produced: metrics, curves, errors and comparisons.

Everything comes from the per-row results stored when the run was scored. Thresholds are either the model's own
decision, tuned on the validation rows, or (for looking around on validation only) set by hand. Nothing is ever
chosen from test rows.
"""

import hashlib
from pathlib import Path

import numpy as np

from classyra.db import models
from classyra.errors import AppError
from classyra.ml import curves, metrics, store
from classyra.services import training
from classyra.services.frames import Data

PARTS = ("val", "test")
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
TEXT_SHOWN = 400


def _finished(session, run_id: str) -> models.ExperimentRun:
    run = training.require_run(session, run_id)
    task = session.get(models.Task, run.task_id) if run.task_id else None
    if training.state_of(run, task)[0] != "succeeded":
        raise AppError(409, "run_not_finished", "Only a finished run can be evaluated.")
    return run


def facts(run: models.ExperimentRun, session, root: Path) -> dict:
    """Classes, task and positive class, without opening the model."""
    summary = run.summary_json or {}
    report = (run.metrics_json or {}).get("val") or (run.metrics_json or {}).get("train")
    classes = report["classes"]
    positive = None
    if summary["task"] == "binary":
        wanted = run.config_json.get("positive_class")
        positive = classes.index(wanted) if wanted in classes else 1
    return {"task": summary["task"], "classes": classes, "positive": positive,
            "multilabel": summary["task"] == "multilabel"}


def tune(truth: np.ndarray, scores: np.ndarray, info: dict) -> tuple[list[float | None], list[str]]:
    """The threshold with the highest F1 on the given (validation) rows, per thresholded output."""
    if info["multilabel"]:
        columns = [(truth[:, i].astype(bool), scores[:, i]) for i in range(len(info["classes"]))]
    else:
        columns = [(truth == info["positive"], scores[:, info["positive"]])]
    chosen, notes, without = [], [], []
    for i, (hit, p) in enumerate(columns):
        if not hit.any() or (not info["multilabel"] and hit.all()):
            chosen.append(0.5)
            without.append(info["classes"][i if info["multilabel"] else info["positive"]])
            continue
        predicted = p[:, None] >= GRID[None, :]
        both = (predicted & hit[:, None]).sum(axis=0)
        f1 = 2 * both / (predicted.sum(axis=0) + hit.sum())
        best = np.flatnonzero(np.isclose(f1, f1.max()))
        chosen.append(float(GRID[best[np.argmin(np.abs(GRID[best] - 0.5))]]))
    if without:
        notes.append(f"Not enough validation rows of both kinds for {', '.join(without[:5])}; 0.5 is kept there.")
    return chosen, notes


def decide(stored: dict, info: dict, values: list[float] | None) -> np.ndarray:
    """Predictions under the given thresholds, or the model's own when there are none."""
    if values is None:
        return stored["predicted"]
    if info["multilabel"]:
        return (stored["scores"] >= np.asarray(values)[None, :]).astype(int)
    positive = info["positive"]
    return np.where(stored["scores"][:, positive] >= values[0], positive, 1 - positive)


def thresholds(session, root: Path, run: models.ExperimentRun, info: dict, part: str, stored: dict,
               mode: str, custom: float | None) -> dict:
    """Which thresholds apply and how they were chosen."""
    available = stored["probabilities"] and stored["scores"] is not None and info["task"] != "multiclass"
    result = {"mode": "default", "available": available, "values": None, "notes": [],
              "source": "The model's own decision rule."}
    if info["task"] == "multiclass":
        result["source"] = "The class with the highest score; multiclass has no threshold."
    elif available:
        result["source"] = "The model's own decision rule (normally a probability of 0.5)."
    if mode == "default":
        return result
    if not available:
        raise AppError(409, "no_threshold", "Thresholds apply to binary and multilabel models that give probabilities.")
    if mode == "tuned":
        validation = store.load(session, root, run.id, "val")
        if validation is None:
            raise AppError(409, "no_validation_predictions",
                           "Tuned thresholds need stored validation results. Score the validation part first.")
        values, notes = tune(validation["truth"], validation["scores"], info)
        return result | {"mode": mode, "values": values, "notes": notes,
                         "source": "Highest F1 on the validation rows, searched from 0.01 to 0.99. "
                                   "Test rows played no part."}
    if part == "test":
        raise AppError(422, "threshold_on_test",
                       "Hand-set thresholds are for the validation part. On test rows use the default or tuned ones.")
    if custom is None:
        raise AppError(422, "threshold_missing", "Give the threshold value.")
    count = len(info["classes"]) if info["multilabel"] else 1
    return result | {"mode": mode, "values": [custom] * count, "source": "Set by hand on the validation part."}


def _report(truth, predicted, stored, info) -> dict:
    if info["multilabel"]:
        return metrics.multi_label(truth, predicted, stored["scores"], info["classes"], stored["probabilities"])
    return metrics.single_label(truth, predicted, stored["scores"], stored["probabilities"], info["classes"],
                                info["positive"])


def test_set(session, run: models.ExperimentRun, ids: np.ndarray | None, part: str) -> dict:
    """Which rows were scored, as a short identity two runs can be compared by."""
    if ids is None:
        a = models.SplitAssignment
        from sqlalchemy import select

        split_id = run.config_json["split_id"]
        ids = np.array(list(session.scalars(select(a.sample_id).where(a.split_set_id == split_id, a.part == part))),
                       dtype=np.int64)
        scored = False
    else:
        scored = True
    digest = hashlib.sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest()[:16]
    return {"rows": int(len(ids)), "identity": digest, "scored": scored}


def context_of(session, run: models.ExperimentRun) -> dict:
    """Everything that says where the numbers come from."""
    experiment = session.get(models.Experiment, run.experiment_id)
    version = session.get(models.DatasetVersion, experiment.version_id)
    dataset = session.get(models.Dataset, version.dataset_id)
    split = session.get(models.SplitSet, run.config_json["split_id"])
    config = run.config_json
    return {
        "run_id": run.id, "number": run.number, "experiment_id": experiment.id, "experiment_name": experiment.name,
        "model_key": run.model_key, "model_name": training.model_name(run.model_key),
        "model_version": run.model_version,
        "engine": "deep" if run.model_key.startswith("dl_") else "classical",
        "dataset": {"id": dataset.id, "name": dataset.name, "modality": dataset.modality},
        "dataset_fingerprint": run.dataset_fingerprint, "split_fingerprint": run.split_fingerprint,
        "split": {"name": split.name, "strategy": split.config_json.get("strategy"),
                  "ratios": split.config_json.get("ratios"), "seed": split.config_json.get("seed"),
                  "group_column": split.config_json.get("group_column")} if split else None,
        "target": run.summary_json["target"], "task": run.summary_json["task"],
        "preprocessing": config.get("steps") or [], "params": config.get("params") or {},
        "options": {k: config.get(k) for k in
                    ("imbalance", "representation", "feature_scaling", "row_limit", "positive_class", "training")
                    if config.get(k)},
        "seed": run.seed, "finished_at": run.finished_at, "test_evaluation_count": run.test_evaluation_count,
    }


def view(session, root: Path, run_id: str, part: str, mode: str, custom: float | None) -> dict:
    run = _finished(session, run_id)
    info = facts(run, session, root)
    measured = run.metrics_json or {}
    result = {
        "context": context_of(session, run), "part": part, "classes": info["classes"],
        "positive": None if info["positive"] is None else info["classes"][info["positive"]],
        "parts": {"val": "val" in measured, "test": run.test_json is not None,
                  "test_rows": (run.summary_json or {}).get("parts", {}).get("test", 0)},
        "history": measured.get("history"), "importance": measured.get("importance"),
        "learning_curve": measured.get("learning_curve"),
        "report": None, "samples": False, "reason": None, "thresholds": None, "curves": None,
        "distribution": None, "sweep": None, "test_set": None,
    }
    if not result["parts"][part]:
        result["reason"] = ("This split has no validation part." if part == "val"
                            else "The test part has not been scored yet.")
        return result
    stored = store.load(session, root, run.id, part)
    result["test_set"] = test_set(session, run, None if stored is None else stored["ids"], part)
    if stored is None:
        result["report"] = run.test_json if part == "test" else measured["val"]
        result["reason"] = ("This run was scored before per-row results were kept, and these older figures count an "
                            "undefined precision as 0. Score it again for correct metrics, curves, thresholds and errors.")
        return result
    chosen = thresholds(session, root, run, info, part, stored, mode, custom)
    truth, predicted = stored["truth"], decide(stored, info, chosen["values"])
    result |= {"samples": True, "thresholds": chosen, "report": _report(truth, predicted, stored, info),
               "curves": curves.build(truth, stored["scores"], info["classes"], info["positive"], info["multilabel"]),
               "distribution": _distribution(truth, predicted, stored, info)}
    if part == "val" and info["task"] == "binary" and chosen["available"]:
        result["sweep"] = _sweep(truth == info["positive"], stored["scores"][:, info["positive"]])
    return result


def _sweep(hit: np.ndarray, p: np.ndarray) -> dict:
    predicted = p[:, None] >= GRID[None, :]
    both, chosen, total = (predicted & hit[:, None]).sum(axis=0), predicted.sum(axis=0), hit.sum()
    ratio = lambda a, b: [None if not d else round(float(n / d), 6) for n, d in zip(a, b)]  # noqa: E731
    return {"thresholds": GRID.tolist(), "precision": ratio(both, chosen),
            "recall": ratio(both, np.full(len(GRID), total)), "f1": ratio(2 * both, chosen + total)}


def _distribution(truth, predicted, stored, info) -> dict:
    names, scores = info["classes"], stored["scores"]
    if info["multilabel"]:
        true, guessed = truth.sum(axis=0), predicted.sum(axis=0)
    else:
        true, guessed = np.bincount(truth, minlength=len(names)), np.bincount(predicted, minlength=len(names))
    result = {"classes": names, "true": true.astype(int).tolist(), "predicted": guessed.astype(int).tolist(),
              "scores": None}
    if scores is None or not stored["probabilities"]:
        return result
    if info["task"] == "multiclass":
        values, mask = scores.max(axis=1), predicted == truth
        labels, title = ("correct", "wrong"), "Probability of the predicted class"
    elif info["task"] == "binary":
        values, mask = scores[:, info["positive"]], truth == info["positive"]
        labels = (f"truly {names[info['positive']]}", f"truly {names[1 - info['positive']]}")
        title = f"Probability of “{names[info['positive']]}”"
    else:
        values, mask = scores.ravel(), truth.ravel().astype(bool)
        labels, title = ("label present", "label absent"), "Label probability"
    edges = np.linspace(0, 1, 21)
    result["scores"] = {"title": title, "edges": edges.round(2).tolist(), "groups": [
        {"name": n, "counts": np.histogram(values[m], bins=edges)[0].astype(int).tolist()}
        for n, m in zip(labels, (mask, ~mask))]}
    return result


def errors(session, root: Path, run_id: str, part: str, mode: str, custom: float | None, show: str,
           true_class: str | None, predicted_class: str | None, order: str, offset: int, limit: int) -> dict:
    """Rows of one part with what the model said, most confident mistakes first by default."""
    run = _finished(session, run_id)
    info = facts(run, session, root)
    stored = store.load(session, root, run.id, part)
    if stored is None:
        raise AppError(409, "no_predictions", "Per-row results are not stored for this part. Score it first.")
    chosen = thresholds(session, root, run, info, part, stored, mode, custom)
    truth, predicted, scores = stored["truth"], decide(stored, info, chosen["values"]), stored["scores"]
    names = info["classes"]
    wrong = (truth != predicted).any(axis=1) if info["multilabel"] else truth != predicted
    keep = {"errors": wrong, "correct": ~wrong, "all": np.ones(len(wrong), dtype=bool)}[show].copy()
    for wanted, values in ((true_class, truth), (predicted_class, predicted)):
        if wanted is not None:
            if wanted not in names:
                raise AppError(422, "unknown_class", "No such class.")
            i = names.index(wanted)
            keep &= values[:, i].astype(bool) if info["multilabel"] else values == i
    confidence = None
    if scores is not None:
        if info["multilabel"]:
            # how far the worst-decided label is on the chosen side
            limit_values = np.asarray(chosen["values"] or [0.5 if stored["probabilities"] else 0.0] * len(names))
            confidence = np.abs(scores - limit_values[None, :]).max(axis=1)
        else:
            confidence = scores[np.arange(len(predicted)), predicted]
    index = np.flatnonzero(keep)
    if order != "row" and confidence is not None:
        ranked = confidence[index] if order == "least_confident" else -confidence[index]
        index = index[np.argsort(ranked, kind="stable")]
    page = index[offset:offset + limit]
    inputs = _inputs(session, run, stored["ids"][page])

    def said(values) -> list[str]:
        if info["multilabel"]:
            return [names[i] for i in np.flatnonzero(values)]
        return [names[int(values)]]

    items = []
    for row, sample_id in zip(page, stored["ids"][page]):
        item = {"sample_id": int(sample_id), "truth": said(truth[row]), "predicted": said(predicted[row]),
                "correct": bool(not wrong[row]), "scores": None, "input": inputs.get(int(sample_id))}
        if scores is not None:
            order_of = np.argsort(-scores[row], kind="stable")[:5]
            item["scores"] = [{"label": names[i], "score": round(float(scores[row, i]), 6)} for i in order_of]
        items.append(item)
    return {"items": items, "total": int(len(index)), "rows": int(len(truth)), "wrong": int(wrong.sum()),
            "probabilities": stored["probabilities"],
            "confidence": None if confidence is None else
            ("distance from the threshold" if info["multilabel"] else "score of the predicted class")}


def _inputs(session, run, ids: np.ndarray) -> dict[int, dict]:
    """What the model was given: a text, a table row, or nothing for images (the app shows the picture)."""
    try:
        data = Data(session, run.config_json["dataset_id"])
    except AppError:
        return {}
    if data.version.fingerprint != run.dataset_fingerprint or data.kind not in ("tabular", "text"):
        return {}
    position = {int(sample_id): i for i, sample_id in enumerate(data.samples["id"])}
    found = [int(i) for i in ids if int(i) in position]
    if data.kind == "text":
        texts = data.text()
        return {i: {"text": texts.iloc[position[i]][:TEXT_SHOWN]} for i in found}
    frame = data.table()
    hidden = set(data.config.get("target_columns") or ["label"])
    columns = [c for c in frame.columns if c not in hidden][:30]
    return {i: {"values": {c: str(frame[c].iloc[position[i]])[:80] for c in columns}} for i in found}


def compare(session, root: Path, run_ids: list[str], part: str, baseline_run_id: str | None = None) -> dict:
    if len(set(run_ids)) != len(run_ids):
        raise AppError(422, "duplicate_run", "Choose different runs.")
    runs = [_finished(session, run_id) for run_id in run_ids]
    items, outdated = [], []
    for run in runs:
        info = facts(run, session, root)
        stored = store.load(session, root, run.id, part)
        report = run.test_json if part == "test" else (run.metrics_json or {}).get("val")
        if stored is None and report is not None:
            outdated.append(f"{training.model_name(run.model_key)}, run {run.number}")
            report = None  # older figures follow other rules and would not line up
        elif report is not None:
            report = _report(stored["truth"], stored["predicted"], stored, info)
        items.append(context_of(session, run) | {
            "classes": info["classes"],
            "positive": None if info["positive"] is None else info["classes"][info["positive"]],
            "test_set": test_set(session, run, None if stored is None else stored["ids"], part),
            "metrics": None if report is None else report["metrics"],
        })
    mismatches = []

    def differ(label: str, value) -> None:
        if len({repr(value(item)) for item in items}) > 1:
            mismatches.append(label)

    differ("The runs use different datasets or dataset versions.", lambda i: i["dataset_fingerprint"])
    differ("The runs predict different targets or task types.", lambda i: (i["target"], i["task"]))
    differ("The classes are not the same.", lambda i: i["classes"])
    differ("The positive class differs, so positive-class metrics describe different things.", lambda i: i["positive"])
    differ("The runs use different splits.", lambda i: i["split_fingerprint"])
    differ(f"The {'test' if part == 'test' else 'validation'} rows scored are not the same set.",
           lambda i: i["test_set"]["identity"])
    if outdated:
        mismatches.append(f"Scored before per-row results were kept, so no figures are shown: {'; '.join(outdated)}. "
                          "Open the run's evaluation and score it again.")
    missing = [f"{i['experiment_name']}, run {i['number']}" for i in items
               if i["metrics"] is None and f"{i['model_name']}, run {i['number']}" not in outdated]
    if missing:
        mismatches.append(f"Not scored on the {'test' if part == 'test' else 'validation'} part: {'; '.join(missing)}.")
    steps = [{s["id"]: (s.get("enabled"), s.get("params")) for s in i["preprocessing"]} for i in items]
    changed = sorted({k for s in steps for k in s if len({repr(other.get(k)) for other in steps}) > 1})
    pinned = next((r.id for r in runs if r.is_baseline), None)
    baseline = baseline_run_id or pinned
    if baseline is not None and baseline not in run_ids:
        raise AppError(422, "baseline_not_selected", "The baseline must be one of the compared runs.")
    if baseline is not None:
        _against_baseline(items, runs, baseline)
    return {"part": part, "comparable": not mismatches, "mismatches": mismatches, "runs": items,
            "preprocessing_differs": changed, "baseline_run_id": baseline,
            "cautions": _cautions(items, runs, changed)}


def _against_baseline(items: list[dict], runs: list, baseline: str) -> None:
    """Differences to the baseline, only for runs that answer the same question on the same rows."""
    base = next(i for i in items if i["run_id"] == baseline)
    same = (("dataset", lambda i: i["dataset_fingerprint"]), ("target", lambda i: (i["target"], i["task"])),
            ("classes", lambda i: (i["classes"], i["positive"])), ("split", lambda i: i["split_fingerprint"]),
            ("scored rows", lambda i: i["test_set"]["identity"]))
    values = {m["name"]: m["value"] for m in base["metrics"] or []}
    for item in items:
        differs = [label for label, get in same if get(item) != get(base)]
        item["differs_from_baseline"] = differs
        item["deltas"] = None
        if item is base or differs or item["metrics"] is None or base["metrics"] is None:
            continue
        item["deltas"] = {m["name"]: round(m["value"] - values[m["name"]], 6) for m in item["metrics"]
                          if m["value"] is not None and values.get(m["name"]) is not None}


def _cautions(items: list[dict], runs: list, preprocessing: list[str]) -> list[str]:
    """Differences that do not forbid ranking but change what a difference in score means."""
    result = []

    def differ(text: str, values) -> None:
        if len({repr(v) for v in values}) > 1:
            result.append(text)

    if preprocessing:
        result.append(f"Preprocessing differs: {', '.join(preprocessing)}.")
    differ("Class imbalance handling differs.", [i["options"].get("imbalance", "none") for i in items])
    differ("Training row limits differ.", [i["options"].get("row_limit", 0) for i in items])
    differ("Image representations or feature scaling differ.",
           [(i["options"].get("representation"), i["options"].get("feature_scaling")) for i in items])
    differ("Test parts were scored a different number of times.", [i["test_evaluation_count"] for i in items])
    # Only what every run recorded: a field that an older run never stored is not a difference.
    shared = set.intersection(*[set(r.env_json or {}) for r in runs]) - {"peak_memory_bytes", "deterministic"}
    differ("Library versions, operating system or device differ.",
           [{k: r.env_json[k] for k in sorted(shared)} for r in runs])
    return result
