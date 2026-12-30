"""Predictions on new input with a saved model and the preprocessing it was trained with."""

import base64
import binascii
import csv
import io
import json
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from classyra.db import models
from classyra.db.base import utcnow
from classyra.errors import AppError
from classyra.ml import store
from classyra.services import evaluation, inference

MAX_ROWS = 5000
MAX_IMAGES = 100
MAX_IMAGE_BYTES = 10 * 1024**2
MAX_PIXELS = 40_000_000
MAX_TEXT = 100_000
ID = re.compile(r"[0-9a-f]{32}")


def _refuse(detail: str) -> AppError:
    return AppError(422, "invalid_input", detail)


def _calibration(session, root: Path, run: models.ExperimentRun) -> dict:
    """Whether calibration of these scores has been measured, and on which rows. None is applied."""
    for part, report in (("test", run.test_json), ("val", (run.metrics_json or {}).get("val"))):
        if report is None:
            continue
        stored = store.load(session, root, run.id, part)
        if stored is None or not stored["probabilities"]:
            continue
        info = evaluation.facts(run, session, root)
        measured = evaluation._report(stored["truth"], stored["predicted"], stored, info)["calibration"]
        if measured:
            return {"evaluated": True, "part": part, "ece": measured["ece"], "rows": int(len(stored["truth"]))}
    return {"evaluated": False, "part": None, "ece": None, "rows": None}


def schema(session, root: Path, run_id: str) -> dict:
    run = evaluation._finished(session, run_id)
    model = inference.Model(session, run, root)
    result = {"context": evaluation.context_of(session, run), "modality": model.modality, "task": model.task,
              "classes": model.classes, "positive": None if model.positive is None else model.classes[model.positive],
              "columns": None, "explain": None, "calibration": _calibration(session, root, run), "tuned_available": False,
              "model_sha256": model.sha256,
              "limits": {"rows": MAX_ROWS, "images": MAX_IMAGES, "image_bytes": MAX_IMAGE_BYTES}}
    if model.modality == "tabular":
        numeric, categorical = model.columns()
        seen = model.categories()
        result["columns"] = [{"name": c, "type": "number", "values": []} for c in numeric]
        result["columns"] += [{"name": c, "type": "category", "values": seen.get(c, [])} for c in categorical]
    from classyra.services import explanation

    result["explain"] = (explanation.image_support(model.deep) if model.modality in ("image", "fashionpedia")
                         else {"available": True, "method": "shap", "reason": None})
    validation = store.load(session, root, run.id, "val")
    result["tuned_available"] = bool(model.task != "multiclass" and validation is not None
                                     and validation["probabilities"])
    return result


def _table(model, rows: list[dict] | None, text: str | None) -> tuple[pd.DataFrame, list[str]]:
    if text is not None:
        try:
            frame = pd.read_csv(io.StringIO(text.lstrip("﻿")), dtype=str, keep_default_na=False,
                                nrows=MAX_ROWS + 1)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise _refuse(f"The CSV cannot be read: {error}") from None
    else:
        frame = pd.DataFrame(rows)
    if not len(frame):
        raise _refuse("There are no rows to predict.")
    if len(frame) > MAX_ROWS:
        raise _refuse(f"A batch is limited to {MAX_ROWS:,} rows.")
    numeric, categorical = model.columns()
    extra = [str(c) for c in frame.columns if c not in numeric + categorical]
    warnings = [f"Columns the model does not use were ignored: {', '.join(extra[:10])}."] if extra else []
    seen = model.categories()
    for name, values in seen.items():
        if name in frame.columns and len(values) < 200:
            new = {str(v) for v in frame[name] if v not in (None, "")} - set(values)
            if new:
                warnings.append(f"“{name}” has values not seen in training: {', '.join(sorted(new)[:5])}.")
    return frame, warnings


def _texts(model, texts: list[str] | None, text: str | None, session) -> list[str]:
    if text is not None:
        columns = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
        if len(columns) < 2:
            raise _refuse("The CSV needs a header row and at least one row of text.")
        header, rows = columns[0], columns[1:]
        config = session.get(models.DatasetVersion, _version_of(session, model.run)).config_json or {}
        wanted = config.get("text_columns") or []
        if all(c in header for c in wanted) and wanted:
            chosen = [header.index(c) for c in wanted]
        elif "text" in header:
            chosen = [header.index("text")]
        else:
            raise _refuse(f"The CSV needs a column called {' and '.join(wanted) or 'text'} (or “text”).")
        texts = [" ".join(row[i] for i in chosen if i < len(row)) for row in rows if any(row)]
    if not texts:
        raise _refuse("There is no text to predict.")
    if len(texts) > MAX_ROWS:
        raise _refuse(f"A batch is limited to {MAX_ROWS:,} texts.")
    for number, item in enumerate(texts, 1):
        if not item.strip():
            raise _refuse(f"Text {number} is empty.")
        if len(item) > MAX_TEXT:
            raise _refuse(f"Text {number} is longer than {MAX_TEXT:,} characters.")
    return texts


def _version_of(session, run) -> str:
    return session.get(models.Experiment, run.experiment_id).version_id


def _images(images: list) -> list[Image.Image]:
    if len(images) > MAX_IMAGES:
        raise _refuse(f"A batch is limited to {MAX_IMAGES} images.")
    result = []
    for item in images:
        name = item["name"]
        try:
            raw = base64.b64decode(item["data"], validate=True)
        except (binascii.Error, ValueError):
            raise _refuse(f"“{name}” did not arrive intact.") from None
        if len(raw) > MAX_IMAGE_BYTES:
            raise _refuse(f"“{name}” is larger than {MAX_IMAGE_BYTES // 1024**2} MB.")
        try:
            with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP", "BMP", "GIF")) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise _refuse(f"“{name}” has too many pixels.")
                source.thumbnail((2048, 2048))
                result.append(source.convert("RGB"))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise _refuse(f"“{name}” is not a readable JPEG, PNG, WebP, BMP or GIF image.") from None
    return result


def predict(session, root: Path, run_id: str, body: dict) -> dict:
    run = evaluation._finished(session, run_id)
    model = inference.Model(session, run, root)
    given = [k for k in ("rows", "texts", "csv", "images") if body.get(k) is not None]
    if len(given) != 1:
        raise _refuse("Send exactly one of: rows, texts, a CSV file, or images.")
    allowed = {"tabular": ("rows", "csv"), "text": ("texts", "csv"), "image": ("images",)}[model.modality]
    if given[0] not in allowed:
        raise _refuse(f"This model reads {model.modality} input.")
    warnings: list[str] = []
    if model.modality == "tabular":
        frame, warnings = _table(model, body.get("rows"), body.get("csv"))
        inputs = [{str(k): None if pd.isna(v) else v for k, v in row.items()} for row in frame.to_dict("records")]
        predicted, scores, probabilities = model.on_frame(inference.prepare_table(model, frame))
    elif model.modality == "text":
        texts = _texts(model, body.get("texts"), body.get("csv"), session)
        inputs = [{"text": t} for t in texts]
        predicted, scores, probabilities = model.on_texts(texts)
    else:
        if not body["images"]:
            raise _refuse("Choose at least one image.")
        pictures = _images(body["images"])
        inputs = [{"file": item["name"]} for item in body["images"]]
        predicted, scores, probabilities = model.on_images(pictures)
        if session.get(models.Dataset, session.get(models.DatasetVersion, _version_of(session, run)).dataset_id
                       ).source == "fashionpedia":
            warnings.append("This model learned from crops of single garments. Send pictures cropped the same way.")

    info = {"task": model.task, "classes": model.classes, "positive": model.positive, "multilabel": model.multilabel}
    stored = {"predicted": predicted, "scores": scores, "probabilities": probabilities}
    mode = body.get("thresholds") or "default"
    values = None
    if mode == "tuned":
        validation = store.load(session, root, run.id, "val")
        if validation is None or not probabilities or model.task == "multiclass":
            raise AppError(409, "no_threshold", "This run has no thresholds tuned on validation.")
        values, notes = evaluation.tune(validation["truth"], validation["scores"], info)
        warnings += notes
        predicted = evaluation.decide(stored, info, values)

    top_k = min(body.get("top_k") or 3, len(model.classes))
    names = model.classes
    items = []
    for i, given_input in enumerate(inputs):
        labels = ([names[j] for j in np.flatnonzero(predicted[i])] if model.multilabel
                  else [names[int(predicted[i])]])
        item = {"index": i + 1, "input": given_input, "labels": labels, "top": None, "per_label": None}
        if scores is not None:
            order = np.argsort(-scores[i], kind="stable")
            chosen = range(len(names)) if model.multilabel or model.task == "binary" else order[:top_k]
            scored = [{"label": names[j], "score": round(float(scores[i, j]), 6)} for j in chosen]
            if model.multilabel:
                limits = values or [0.5 if probabilities else 0.0] * len(names)
                item["per_label"] = [s | {"threshold": limits[j], "assigned": bool(predicted[i][j])}
                                     for j, s in enumerate(scored)]
                item["per_label"].sort(key=lambda s: -s["score"])
            else:
                item["top"] = sorted(scored, key=lambda s: -s["score"])
        items.append(item)

    result = {
        "id": uuid.uuid4().hex, "predicted_at": utcnow().isoformat(),
        "model": {"run_id": run.id, "run_number": run.number, "name": evaluation.context_of(session, run)["model_name"],
                  "version": run.model_version, "sha256": model.sha256},
        "task": model.task, "score_kind": None if scores is None else "probability" if probabilities else "decision",
        "calibration": _calibration(session, root, run), "thresholds": mode, "threshold_values": values,
        "warnings": warnings, "items": items,
    }
    folder = root / "runs" / run.id / "batches"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{result['id']}.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    return result


def load(root: Path, run_id: str, prediction_id: str) -> dict:
    if not ID.fullmatch(prediction_id) or not ID.fullmatch(run_id.replace("-", "")):
        raise AppError(404, "prediction_not_found", "No prediction has this ID.")
    path = root / "runs" / run_id / "batches" / f"{prediction_id}.json"
    if not path.is_file():
        raise AppError(404, "prediction_not_found", "No prediction has this ID.")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe(value):
    """A spreadsheet must not run a cell as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def as_csv(result: dict) -> str:
    model = result["model"]
    inputs = list(dict.fromkeys(k for item in result["items"] for k in item["input"]))
    scored = list(dict.fromkeys(
        s["label"] for item in result["items"] for s in (item["per_label"] or item["top"] or [])))
    kind = {"probability": "probability_uncalibrated", "decision": "decision_score", None: "score"}[result["score_kind"]]
    header = ["index", *[f"input:{k}" for k in inputs], "predicted", *[f"{kind}:{label}" for label in scored],
              "model", "run", "model_version", "model_sha256", "thresholds", "predicted_at"]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([_safe(h) for h in header])
    for item in result["items"]:
        scores = {s["label"]: s["score"] for s in (item["per_label"] or item["top"] or [])}
        row = [item["index"], *[item["input"].get(k, "") for k in inputs], "|".join(item["labels"]),
               *[scores.get(label, "") for label in scored], model["name"], model["run_number"], model["version"],
               model["sha256"], result["thresholds"], result["predicted_at"]]
        writer.writerow([_safe(v) for v in row])
    return out.getvalue()
