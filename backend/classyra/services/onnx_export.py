"""A saved model as an ONNX file, checked against the original before it is handed out.

The file holds the model itself. For tables it also holds the preprocessing when every step of it can be
converted; otherwise, and for text and images, it takes prepared numbers and `classyra.json` says how
they were made. `example.npz` has a few inputs with the scores ONNX Runtime gave for them.
"""

import io
import json
import logging
import warnings
import zipfile
from pathlib import Path

import numpy as np

from classyra import __version__
from classyra.errors import AppError
from classyra.prep import catalog
from classyra.services import evaluation, inference

log = logging.getLogger("classyra.onnx")
CHECKED_ROWS = 200
EXAMPLE_ROWS = 5
TOLERANCE = 1e-4  # relative to the size of the score
REQUIRED_AGREEMENT = 0.99  # trees compare in 32 bits, so a value on a split point may go the other way


def _refuse(detail: str, code: str = "onnx_unsupported") -> AppError:
    return AppError(409, code, detail)


def _register_boosting() -> None:
    from lightgbm import LGBMClassifier
    from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
    from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
    from skl2onnx import update_registered_converter
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
    from xgboost import XGBClassifier

    for kind, alias, converter in ((XGBClassifier, "XGBoostXGBClassifier", convert_xgboost),
                                   (LGBMClassifier, "LightGbmLGBMClassifier", convert_lightgbm)):
        update_registered_converter(kind, alias, calculate_linear_classifier_output_shapes, converter,
                                    options={"nocl": [True, False], "zipmap": [True, False, "columns"]})


def _convert(estimator, width: int, name: str) -> bytes:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    from classyra.ml.boost import XGBoost

    _register_boosting()
    estimator = estimator.model_ if isinstance(estimator, XGBoost) else estimator
    types = [(name, FloatTensorType([None, width]))]
    opset = {"": 17, "ai.onnx.ml": 3}
    try:
        made = convert_sklearn(estimator, initial_types=types, target_opset=opset,
                               options={id(estimator): {"zipmap": False}})
    except NameError:  # classifiers without probabilities have no such option
        made = convert_sklearn(estimator, initial_types=types, target_opset=opset)
    return made.SerializeToString()


def _run(content: bytes, inputs: np.ndarray) -> np.ndarray:
    """Scores from ONNX Runtime, as (rows, columns)."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(content, options, providers=["CPUExecutionProvider"])
    made = session.run(None, {session.get_inputs()[0].name: inputs})
    scores = np.asarray(made[-1])
    if scores.ndim == 3:  # native multilabel trees: one (rows, 2) block per label
        scores = scores[:, :, 1].T
    return scores.astype(np.float64)


def _agreement(found: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """(share of rows whose scores match, largest difference)."""
    difference = np.abs(found - reference)
    good = (difference <= TOLERANCE * np.maximum(1.0, np.abs(reference))).all(axis=1)
    return float(good.mean()), float(difference.max())


def _match(found: np.ndarray, reference: np.ndarray, expected: list[int]):
    """Which class each ONNX column belongs to. Some converters give two-class columns the other way round."""
    orders = [expected] + ([expected[::-1]] if len(expected) == 2 else [])
    results = [(_agreement(found, reference[:, order]), order) for order in orders if found.shape[1] == len(order)]
    if not results:
        raise _refuse("The converted model has a different number of outputs than the saved one.", "onnx_mismatch")
    (share, largest), order = max(results, key=lambda r: r[0][0])
    if share < REQUIRED_AGREEMENT:
        raise _refuse(f"The converted model does not reproduce the saved one: only {share:.1%} of rows match "
                      f"(largest difference {largest:.3g}), so nothing was exported.", "onnx_mismatch")
    return order, share, largest


def _rows(found) -> np.ndarray:
    for part in ("test", "val", "train"):
        if len(found.rows.get(part, [])):
            return found.rows[part][:CHECKED_ROWS]
    raise _refuse("There are no rows to check the converted model against.")


def _classical(model, found, positions):
    """(onnx bytes, input name, inputs, reference scores, ONNX column classes, description of the input)."""
    from sklearn.multiclass import OneVsRestClassifier

    from classyra.ml import features, problem
    from classyra.ml.problem import densify

    pipeline = model.pipeline
    estimator = pipeline.named_steps["model"]
    raw = found.inputs(positions)
    predicted, reference, probabilities = problem.predict(pipeline, raw, len(model.classes), model.multilabel)
    if reference is None:
        raise _refuse("This model gives labels without scores, so its conversion cannot be checked.")
    if model.multilabel:
        expected = list(range(len(model.classes)))
    else:
        expected = [int(c) for c in estimator.classes_]
        if hasattr(estimator, "model_"):  # XGBoost wrapper: inner labels are renumbered
            expected = [int(estimator.classes_[int(c)]) for c in estimator.model_.classes_]
    matrix = np.asarray(densify(pipeline[:-1].transform(raw) if len(pipeline) > 1 else raw), dtype=np.float32)

    if model.modality == "tabular":
        numeric, categorical = model.columns()
        if not categorical and not isinstance(estimator, OneVsRestClassifier):
            whole = _whole_table(pipeline, numeric)
            if whole is not None:
                values = raw[numeric].to_numpy(dtype=np.float32)
                try:
                    order, share, largest = _match(_run(whole, values), reference, expected)
                    description = {"holds_preprocessing": True, "columns": numeric,
                                   "note": "One row per sample, columns in this order, NaN where a value is missing."}
                    return whole, "columns", values, reference, order, description, probabilities
                except AppError:
                    log.info("the whole pipeline does not reproduce; exporting the model without preprocessing")
        transformer = pipeline[:-1]
        names = [str(n) for n in transformer.get_feature_names_out()] if _has_names(transformer) else None
        description = {"holds_preprocessing": False, "columns": numeric + categorical, "features": names,
                       "note": "The input is the table after the saved preprocessing, not the table itself."}
    elif model.modality == "text":
        vectorizer = pipeline.named_steps["vectorize"]
        order_of = sorted(vectorizer.vocabulary_.items(), key=lambda kv: kv[1])
        description = {"holds_preprocessing": False, "vocabulary": [term for term, _ in order_of],
                       "idf": getattr(vectorizer, "idf_", None),
                       "vectorizer": {"type": type(vectorizer).__name__, "analyzer": vectorizer.analyzer,
                                      "ngram_range": list(vectorizer.ngram_range), "binary": vectorizer.binary,
                                      "sublinear_tf": getattr(vectorizer, "sublinear_tf", False)},
                       "normalize": catalog.by_id(model.config.get("steps") or found.steps)["normalize"]["params"],
                       "note": "The input is the vectorized text, one column per vocabulary term."}
    else:
        description = {"holds_preprocessing": False, "representation": model.config.get("representation") or "hog_color",
                       "note": "The input is the feature vector Classyra extracts from each picture."}
    last = pipeline[-1]
    try:
        content = _convert(last, matrix.shape[1], "features")
    except Exception as error:
        log.info("conversion failed", exc_info=True)
        raise _refuse(f"{type(estimator).__name__} cannot be converted to ONNX here "
                      f"({str(error).strip().splitlines()[0][:200] if str(error).strip() else type(error).__name__}).") from None
    order, _, _ = _match(_run(content, matrix), reference, expected)
    return content, "features", matrix, reference, order, description, probabilities


def _has_names(transformer) -> bool:
    try:
        transformer.get_feature_names_out()
    except Exception:
        return False
    return True


def _whole_table(pipeline, numeric: list[str]) -> bytes | None:
    """The preprocessing and the model in one graph, when the converter knows every step."""
    from sklearn.pipeline import Pipeline

    try:
        branch = pipeline.named_steps["columns"].named_transformers_["numeric"]
        steps = [(name, step) for name, step in branch.steps]
        steps += [(name, step) for name, step in pipeline.steps if name not in ("columns", "dense")]
        return _convert(Pipeline(steps), len(numeric), "columns")
    except Exception:
        log.info("the preprocessing cannot be converted", exc_info=True)
        return None


def _network(model, found, positions):
    import torch
    from torch import nn

    from classyra.dl import data

    predictor = model.predictor
    predictor.model.cpu().eval()
    predictor.device = torch.device("cpu")
    _, reference, probabilities = model.on_rows(found, positions)
    state = predictor.state
    pictures = data.dataset(found, state, positions, {})
    matrix = np.stack([np.asarray(pictures[i][0]) for i in range(len(pictures))])

    class Scores(nn.Module):
        """The network followed by the step from logits to scores, in the order of the class names."""

        def __init__(self, network, task, positive):
            super().__init__()
            self.network, self.task, self.positive = network, task, positive

        def forward(self, x):
            logits = self.network(x)
            if self.task == "multilabel":
                return torch.sigmoid(logits)
            if self.task == "binary":
                p = torch.sigmoid(logits[:, :1])
                return torch.cat([1 - p, p] if self.positive == 1 else [p, 1 - p], dim=1)
            return torch.softmax(logits, dim=1)

    name = {"tabular": "features", "text": "token_ids"}.get(model.modality, "pixels")
    out = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Scores(predictor.model, model.task, model.positive).eval(), (torch.from_numpy(matrix[:2]),),
                          out, input_names=[name], output_names=["scores"], opset_version=17, dynamo=False,
                          dynamic_axes={name: {0: "batch"}, "scores": {0: "batch"}})
    content = out.getvalue()
    if model.modality == "tabular":
        numeric, categorical = model.columns()
        description = {"holds_preprocessing": False, "columns": numeric + categorical,
                       "note": "The input is the table after the saved preprocessing, not the table itself."}
    elif model.modality == "text":
        description = {"holds_preprocessing": False, "tokens": state["tokens"], "max_length": state["max_length"],
                       "first_token_id": 2, "padding_id": 0, "unknown_id": data.UNKNOWN,
                       "steps": state["steps"],
                       "note": "Token ids: position in `tokens` plus 2, padded with 0 up to max_length."}
    else:
        description = {"holds_preprocessing": False, "size": state["size"], "normalization": state["normalization"],
                       "steps": state["steps"],
                       "note": "Resize as `steps` says, divide by 255, subtract mean, divide by std; channels first."}
    order = list(range(len(model.classes)))
    _match(_run(content, matrix), reference, order)  # the wrapper already puts the columns in class order
    return content, name, matrix, reference, order, description, probabilities


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def export(session, root: Path, run_id: str) -> tuple[str, bytes]:
    """(file name, ZIP bytes) for a finished run."""
    run = evaluation._finished(session, run_id)
    model = inference.Model(session, run, root)
    found = model.open(session)
    positions = _rows(found)
    made = _network(model, found, positions) if model.deep else _classical(model, found, positions)
    content, name, matrix, reference, order, description, probabilities = made

    import onnx

    onnx.checker.check_model(onnx.load_model_from_string(content))
    scores = _run(content, matrix)
    share, largest = _agreement(scores, reference[:, order])
    context = evaluation.context_of(session, run)
    card = {
        "made_by": f"Classyra {__version__}",
        "model": {"name": context["model_name"], "version": run.model_version, "run": run.number,
                  "experiment": context["experiment_name"], "dataset": context["dataset"]["name"],
                  "source_sha256": model.sha256},
        "task": model.task, "classes": model.classes,
        "input": {"name": name, "type": str(matrix.dtype), "shape": [None, *matrix.shape[1:]], **description},
        "output": {"name": "the last output of the graph", "kind": "probability" if probabilities else "decision value",
                   "columns": [model.classes[i] for i in order]},
        "checked": {"rows": int(len(matrix)), "matching_rows": share, "largest_difference": largest,
                    "tolerance": TOLERANCE, "runtime": "onnxruntime, CPU"},
    }
    example = io.BytesIO()
    np.savez_compressed(example, input=matrix[:EXAMPLE_ROWS], scores=scores[:EXAMPLE_ROWS])
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("model.onnx", content)
        archive.writestr("classyra.json", json.dumps(card, ensure_ascii=False, indent=2, default=_plain))
        archive.writestr("example.npz", example.getvalue())
    return f"classyra-onnx-run{run.number}-{run.model_key}.zip", out.getvalue()
