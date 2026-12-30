"""Curve points computed from stored scores. A curve that would be meaningless is left out with a reason."""

import numpy as np
from sklearn import metrics as sk

POINTS = 200
SHOWN = 8


def _thin(*arrays) -> list[list[float]]:
    n = len(arrays[0])
    keep = np.unique(np.linspace(0, n - 1, min(n, POINTS)).round().astype(int))
    return [np.round(a[keep], 6).tolist() for a in arrays]


def _pair(hit: np.ndarray, score: np.ndarray, name: str) -> tuple[dict, dict]:
    fpr, tpr, _ = sk.roc_curve(hit, score)
    precision, recall, _ = sk.precision_recall_curve(hit, score)
    x, y = _thin(fpr, tpr)
    r, p = _thin(recall[::-1], precision[::-1])
    return ({"name": name, "x": x, "y": y, "area": round(float(sk.auc(fpr, tpr)), 6)},
            {"name": name, "x": r, "y": p, "area": round(float(sk.average_precision_score(hit, score)), 6),
             "baseline": round(float(hit.mean()), 6)})


def build(truth: np.ndarray, scores: np.ndarray | None, names: list[str], positive: int | None,
          multilabel: bool) -> dict:
    empty = {"roc": [], "pr": [], "reason": None, "note": None}
    if scores is None:
        return empty | {"reason": "This model gives no scores, so curves cannot be drawn."}
    if multilabel:
        columns = {i: truth[:, i].astype(bool) for i in range(len(names))}
    elif positive is not None:
        columns = {positive: truth == positive}
    else:
        columns = {i: truth == i for i in range(len(names))}
    usable = [i for i, hit in columns.items() if 0 < hit.sum() < len(hit)]
    if not usable:
        return empty | {"reason": "Only one class is present in these rows."}
    shown = sorted(usable, key=lambda i: -columns[i].sum())[:SHOWN]
    pairs = [_pair(columns[i], scores[:, i], names[i]) for i in shown]
    if multilabel:
        hit = truth.ravel().astype(bool)
        pairs.insert(0, _pair(hit, scores.ravel(), "all labels (micro)"))
    note = None
    if len(shown) < len(columns) and (multilabel or positive is None):
        note = f"Showing {len(shown)} of {len(columns)}: the most frequent ones that have both outcomes."
    return empty | {"roc": [a for a, _ in pairs], "pr": [b for _, b in pairs], "note": note}
