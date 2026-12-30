"""Classification metrics. A metric that cannot be computed says why instead of showing a number."""

import numpy as np
from sklearn import metrics as sk

CONFUSION_LIMIT = 50
ECE_BINS = 10


def _value(name: str, value=None, reason: str | None = None) -> dict:
    if value is not None and not np.isfinite(value):
        value, reason = None, "Not defined for these rows."
    return {"name": name, "value": None if value is None else round(float(value), 6), "na_reason": reason}


def _number(value) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), 6)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """NaN, never 0, where there is nothing to divide by."""
    return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 0)


def _averages(name: str, values: np.ndarray, support: np.ndarray, names: list[str], why: str) -> list[dict]:
    """Macro and weighted means over classes that have rows. One undefined class makes the mean undefined."""
    present = support > 0
    missing = np.flatnonzero(present & np.isnan(values))
    if not present.any() or len(missing):
        shown = ", ".join(f"“{names[i]}”" for i in missing[:3])
        reason = f"{why}: {shown}{'…' if len(missing) > 3 else ''}." if len(missing) else "No class has a row here."
        return [_value(f"{name}_macro", None, reason), _value(f"{name}_weighted", None, reason)]
    return [_value(f"{name}_macro", values[present].mean()),
            _value(f"{name}_weighted", np.average(values[present], weights=support[present]))]


def calibration(hit: np.ndarray, probability: np.ndarray) -> dict:
    """Reliability bins and expected calibration error of predicted probabilities against what happened."""
    index = np.minimum((probability * ECE_BINS).astype(int), ECE_BINS - 1)
    bins, error = [], 0.0
    for b in range(ECE_BINS):
        inside = index == b
        if inside.any():
            mean, observed = float(probability[inside].mean()), float(hit[inside].mean())
            error += inside.mean() * abs(mean - observed)
            bins.append({"mean_probability": round(mean, 6), "observed": round(observed, 6), "count": int(inside.sum())})
    return {"bins": bins, "ece": round(float(error), 6)}


def single_label(truth: np.ndarray, predicted: np.ndarray, scores: np.ndarray | None, probabilities: bool,
                 names: list[str], positive: int | None) -> dict:
    """`scores` has one column per class in `names`."""
    classes = np.arange(len(names))
    matrix = sk.confusion_matrix(truth, predicted, labels=classes)
    hits, support, chosen = np.diag(matrix).astype(float), matrix.sum(axis=1), matrix.sum(axis=0)
    precision, recall = _ratio(hits, chosen), _ratio(hits, support)
    f1 = _ratio(2 * hits, support + chosen)
    present = support > 0
    one_class = "Only one class is present."
    accuracy = sk.accuracy_score(truth, predicted)
    values = [
        _value("accuracy", accuracy),
        _value("balanced_accuracy", recall[present].mean()),
        *_averages("precision", precision, support, names, "Never predicted, so precision is undefined"),
        *_averages("recall", recall, support, names, "No rows"),
        *_averages("f1", f1, support, names, "No rows and never predicted"),
        _value("f1_micro", accuracy),  # equals accuracy when every row has exactly one label
        _value("mcc", sk.matthews_corrcoef(truth, predicted) if present.sum() > 1 else None,
               None if present.sum() > 1 else one_class),
    ]
    reason = "This model gives no scores." if scores is None else one_class if present.sum() < 2 else None
    no_probabilities = None if scores is not None and probabilities else "This model gives no probabilities."
    per_auc = [None] * len(names)
    per_ap = [None] * len(names)
    if scores is not None:
        for c in classes:
            if 0 < support[c] < len(truth):
                per_auc[c] = sk.roc_auc_score(truth == c, scores[:, c])
                per_ap[c] = sk.average_precision_score(truth == c, scores[:, c])
    reliability = None
    if positive is not None:  # binary
        never, absent = "No row was predicted positive.", "No positive row is present."
        values += [
            _value("precision_positive", _number(precision[positive]), None if chosen[positive] else never),
            _value("recall_positive", _number(recall[positive]), None if support[positive] else absent),
            _value("f1_positive", _number(f1[positive]),
                   None if support[positive] + chosen[positive] else "No positive row, real or predicted."),
            _value("roc_auc", None if reason else per_auc[positive], reason),
            _value("average_precision", None if reason else per_ap[positive], reason),
        ]
    else:
        missing = reason or (None if present.all() else "Some classes have no rows here.")
        values += [
            _value("roc_auc_ovr_macro", None if missing else np.mean(per_auc), missing),
            _value("average_precision_macro", None if missing else np.mean(per_ap), missing),
        ]
        for k in (2, 3, 5):
            if k < len(names):
                if scores is None:
                    values.append(_value(f"top_{k}_accuracy", None, "This model gives no scores."))
                else:
                    best = np.argsort(-scores, axis=1, kind="stable")[:, :k]
                    values.append(_value(f"top_{k}_accuracy", (best == truth[:, None]).any(axis=1).mean()))
    if no_probabilities:
        values += [_value(n, None, no_probabilities) for n in ("log_loss", "brier_score", "expected_calibration_error")]
    else:
        clipped = np.clip(scores, 1e-15, 1)
        values.append(_value("log_loss", -np.mean(np.log(clipped[np.arange(len(truth)), truth]))))
        if positive is not None:
            hit, p = truth == positive, scores[:, positive]
            brier = np.mean((p - hit) ** 2)
            reliability = calibration(hit, p) | {"of": f"probability of “{names[positive]}”"}
        else:
            onehot = np.eye(len(names))[truth]
            brier = np.mean(((scores - onehot) ** 2).sum(axis=1))
            reliability = calibration(predicted == truth, scores[np.arange(len(truth)), predicted])
            reliability["of"] = "probability of the predicted class"
        values += [_value("brier_score", brier), _value("expected_calibration_error", reliability["ece"])]
    values.append(_value("majority_class_accuracy", support.max() / len(truth)))
    return {
        "samples": int(len(truth)),
        "metrics": values,
        "per_class": [
            {"name": n, "support": int(support[i]), "predicted": int(chosen[i]), "precision": _number(precision[i]),
             "recall": _number(recall[i]), "f1": _number(f1[i]), "roc_auc": _number(per_auc[i]),
             "average_precision": _number(per_ap[i])}
            for i, n in enumerate(names)
        ],
        "confusion": matrix.tolist() if len(names) <= CONFUSION_LIMIT else None,
        "calibration": reliability,
        "classes": names,
    }


def multi_label(truth: np.ndarray, predicted: np.ndarray, scores: np.ndarray | None, names: list[str],
                probabilities: bool | None = None) -> dict:
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    support, chosen = truth.sum(axis=0), predicted.sum(axis=0)
    hits = (truth & predicted).sum(axis=0).astype(float)
    precision, recall = _ratio(hits, chosen), _ratio(hits, support)
    f1 = _ratio(2 * hits, support + chosen)
    present = support > 0
    none = "No label has a positive example here."
    average_precision = np.full(len(names), np.nan)
    if scores is not None:
        for i in np.flatnonzero(present):
            average_precision[i] = sk.average_precision_score(truth[:, i], scores[:, i])
    total_hits, total_chosen, total_support = hits.sum(), chosen.sum(), support.sum()
    # f1 of one row is 2·overlap / (true + predicted), undefined when both are empty
    sizes = truth.sum(axis=1) + predicted.sum(axis=1)
    values = [
        _value("subset_accuracy", sk.accuracy_score(truth, predicted)),
        _value("hamming_loss", sk.hamming_loss(truth, predicted)),
        _value("precision_micro", total_hits / total_chosen if total_chosen else None,
               None if total_chosen else "Nothing was predicted."),
        _value("recall_micro", total_hits / total_support if total_support else None,
               None if total_support else none),
        _value("f1_micro", 2 * total_hits / (total_support + total_chosen) if total_support + total_chosen else None,
               None if total_support + total_chosen else "No label is true or predicted."),
        *_averages("precision", precision, support, names, "Never predicted, so precision is undefined"),
        *_averages("recall", recall, support, names, "No positive rows"),
        *_averages("f1", f1, support, names, "No positive rows and never predicted"),
        _value("f1_samples", np.mean(2 * (truth & predicted).sum(axis=1) / sizes) if (sizes > 0).all() else None,
               None if (sizes > 0).all() else "Some rows have no true and no predicted label."),
        _value("mean_average_precision", np.nanmean(average_precision) if scores is not None and present.any() else None,
               None if scores is not None and present.any() else ("This model gives no scores." if scores is None else none)),
    ]
    return {
        "samples": int(len(truth)),
        "labels_without_positives": int((~present).sum()),
        "metrics": values,
        "per_class": [
            {"name": n, "support": int(support[i]), "predicted": int(chosen[i]), "precision": _number(precision[i]),
             "recall": _number(recall[i]), "f1": _number(f1[i]), "average_precision": _number(average_precision[i])}
            for i, n in enumerate(names)
        ],
        "confusion": None,
        "calibration": (calibration(truth.ravel(), np.asarray(scores).ravel()) | {"of": "label probabilities, all labels pooled"}
                        if scores is not None and probabilities else None),
        "classes": names,
    }


def pick(report: dict, name: str) -> float | None:
    return next((m["value"] for m in report["metrics"] if m["name"] == name), None)
