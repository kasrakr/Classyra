"""Why a saved model answered what it did, for one input."""

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd

from classyra.errors import AppError
from classyra.services import evaluation, inference, prediction

SHOWN_AT_LEAST = 320
BACKGROUND_ROWS = 40
ROW_BUDGET = 60_000  # about how many made-up rows are scored for one table explanation
TEXT_BUDGET = 3000
MAX_COLUMNS = 200
MAX_PARTS = 60  # longer texts are explained in runs of neighbouring words


def image_support(deep: bool) -> dict:
    """Whether Grad-CAM applies to an image model."""
    reason = None if deep else (
        "This model reads hand-made features (HOG, colour or pixel values), so it has no convolution layers for "
        "Grad-CAM to read. Train Small CNN, ResNet-18 or MobileNetV3 to see heatmaps.")
    return {"available": deep, "method": "grad-cam" if deep else None, "reason": reason}


def _data_url(picture) -> str:
    out = io.BytesIO()
    picture.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _sample_picture(session, model, sample_id: int):
    """The dataset row as the training code reads it."""
    found = model.open(session)
    return found.load(_position(found, sample_id))


def explain(session, root: Path, run_id: str, body: dict) -> dict:
    """Grad-CAM for a picture, SHAP values for a table row or a text."""
    run = evaluation._finished(session, run_id)
    given = [k for k in ("image", "row", "text", "sample_id") if body.get(k) is not None]
    if len(given) != 1:
        raise AppError(422, "invalid_input", "Send exactly one of: an image, a row, a text, or a sample_id.")
    model = inference.Model(session, run, root)
    modality = "image" if model.modality == "fashionpedia" else model.modality
    if given[0] != "sample_id" and given[0] != {"image": "image", "tabular": "row", "text": "text"}[modality]:
        raise AppError(422, "invalid_input", f"This model reads {model.modality} input.")
    label = body.get("label")
    if label is not None and label not in model.classes:
        raise AppError(422, "unknown_class", "No such class.")
    if modality == "image":
        return _heatmap(session, model, body.get("image"), body.get("sample_id"), label)
    if modality == "tabular":
        return _table(session, model, body.get("row"), body.get("sample_id"), label)
    return _words(session, model, body.get("text"), body.get("sample_id"), label)


def _choose(model, predicted, scores, label: str | None) -> tuple[int, list[str]]:
    """(the class to explain, the classes the model gave)."""
    names = model.classes
    if model.multilabel:
        said = [names[i] for i in np.flatnonzero(predicted[0])]
        first = int(np.argmax(scores[0]))
    else:
        said, first = [names[int(predicted[0])]], int(predicted[0])
    return (first if label is None else names.index(label)), said


def _shap(model, score_of, inputs: int, budget: int, label: str | None) -> dict:
    """`score_of(masks)` gives (predictions, scores, probabilities) of the made-up inputs, averaged per coalition."""
    from classyra.ml import shapley

    predicted, scores, probabilities = score_of(np.ones((1, inputs), dtype=bool))
    if scores is None:
        raise AppError(422, "not_explainable", "This model gives labels without scores, so there is nothing to split up.")
    chosen, said = _choose(model, predicted, scores, label)
    found, base, full, exact, orders = shapley.values(lambda masks: score_of(masks)[1][:, chosen], inputs, budget)
    return {
        "method": "shap", "label": model.classes[chosen], "predicted": said, "classes": model.classes,
        "score_kind": "probability" if probabilities else "decision", "score": full, "base": base,
        "exact": exact, "orders": orders, "contributions": found,
    }


def _position(found, sample_id: int) -> int:
    position = np.flatnonzero(found.data.samples["id"].to_numpy() == sample_id)
    if not len(position):
        raise AppError(404, "sample_not_found", "This dataset has no such sample.")
    return int(position[0])


def _table(session, model, row: dict | None, sample_id: int | None, label: str | None) -> dict:
    numeric, categorical = model.columns()
    columns = numeric + categorical
    if len(columns) > MAX_COLUMNS:
        raise AppError(422, "not_explainable", f"SHAP values are limited to tables with up to {MAX_COLUMNS} columns.")
    frame = None if row is None else inference.prepare_table(model, pd.DataFrame([row]))
    found = model.open(session)  # the background rows come from the training part
    if frame is None:
        frame = found.inputs(np.array([_position(found, sample_id)]))[columns]
    train = found.rows["train"]
    picked = np.random.default_rng(0).choice(train, size=min(BACKGROUND_ROWS, len(train)), replace=False)
    background = found.inputs(np.sort(picked))[columns]
    rows = len(background)

    def score_of(masks: np.ndarray):
        kept = np.repeat(masks, rows, axis=0)
        made = {}
        for j, name in enumerate(columns):
            values = np.tile(background[name].to_numpy(), len(masks))
            values[kept[:, j]] = frame[name].iloc[0]
            made[name] = pd.Series(values, dtype=background[name].dtype)
        predicted, scores, probabilities = model.on_frame(pd.DataFrame(made))
        if scores is not None:
            scores = np.asarray(scores).reshape(len(masks), rows, -1).mean(axis=1)
        return predicted, scores, probabilities

    result = _shap(model, score_of, len(columns), ROW_BUDGET // rows, label)
    # every column kept gives `rows` copies of the row itself, so the first prediction is the row's own
    parts = result.pop("contributions")
    features = [{"name": name, "value": _shown(frame[name].iloc[0]), "contribution": float(value)}
                for name, value in zip(columns, parts)]
    features.sort(key=lambda f: -abs(f["contribution"]))
    return result | {"kind": "tabular", "features": features, "parts": None, "background_rows": rows}


def _shown(value) -> str:
    if pd.isna(value):
        return "(missing)"
    return f"{value:g}" if isinstance(value, float) else str(value)[:80]


def _words(session, model, text: str | None, sample_id: int | None, label: str | None) -> dict:
    if text is None:
        found = model.open(session)
        text = str(found.inputs(np.array([_position(found, sample_id)])).iloc[0])
    words = text.split()
    if not words:
        raise AppError(422, "invalid_input", "There is no text to explain.")
    size = -(-len(words) // MAX_PARTS)
    parts = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]

    def score_of(masks: np.ndarray):
        return model.on_texts([" ".join(p for p, keep in zip(parts, mask) if keep) for mask in masks])

    result = _shap(model, score_of, len(parts), TEXT_BUDGET, label)
    found_parts = [{"text": p, "contribution": float(v)} for p, v in zip(parts, result.pop("contributions"))]
    features = sorted(({"name": p["text"], "value": None, "contribution": p["contribution"]} for p in found_parts),
                      key=lambda f: -abs(f["contribution"]))
    return result | {"kind": "text", "features": features, "parts": found_parts, "background_rows": 0}


def _heatmap(session, model, image: dict | None, sample_id: int | None, label: str | None) -> dict:
    if not model.deep:
        raise AppError(422, "not_explainable", image_support(False)["reason"])
    picture = prediction._images([image])[0] if image is not None else _sample_picture(session, model, sample_id)

    from classyra.dl import gradcam

    predicted, scores, _ = model.on_images([picture])
    names = model.classes
    chosen, said = _choose(model, predicted, scores, label)
    # a binary model has one logit, for the positive class
    single = model.task == "binary"
    output, sign = (0, 1.0 if chosen == model.positive else -1.0) if single else (chosen, 1.0)

    view, pixels = model.pixels(picture)
    network = model.predictor.model
    cam = gradcam.heatmap(network, pixels.to(model.predictor.device), output, sign)
    size = max(view.width, SHOWN_AT_LEAST)
    shown, painted = gradcam.overlay(view, cam, size)
    return {
        "method": "grad-cam", "kind": "image", "label": names[chosen], "score": round(float(scores[0, chosen]), 6),
        "predicted": said, "classes": names, "layer": gradcam.target_layer(network)[0],
        "map_size": [int(cam.shape[0]), int(cam.shape[1])], "input_size": view.width,
        "empty": not bool(cam.any()), "view": _data_url(shown), "overlay": _data_url(painted),
    }
