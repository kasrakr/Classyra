"""Fit a preprocessing configuration on a split's training part and report what it does.

Only training rows are ever passed to a `fit`. Validation and test rows are transformed with what was
learned, and their values are never returned to the screen.
"""

import base64
import io

import re

import numpy as np
import pandas as pd
from PIL import Image

from classyra.data_io import fashionpedia
from classyra.db import models
from classyra.errors import AppError
from classyra.prep import catalog, image, tabular, text
from classyra.services import datasets, splits
from classyra.services.frames import Data

FIT_LIMIT = 20_000
STAT_IMAGES = 500


def _refuse(detail: str) -> AppError:
    return AppError(422, "cannot_preprocess", detail)


def modality_of(data: Data) -> str:
    return {"fashionpedia": "image"}.get(data.kind, data.kind)


def _class_counts(labels: list[list[int]], names: list[str], rows) -> dict[str, int]:
    counts = np.bincount([c for i in rows for c in labels[i]], minlength=len(names))
    return {name: int(c) for name, c in zip(names, counts)}


def _imbalance(step: dict, labels, names, rows: np.ndarray, multilabel: bool, seed: int) -> dict:
    before = _class_counts(labels, names, rows)
    result = {"before": before, "after": before, "weights": None, "summary": "Off."}
    if not step["enabled"]:
        return result
    method = step["params"]["method"]
    if method == "class_weight":
        if multilabel:
            weights = {n: round((len(rows) - c) / c, 4) for n, c in before.items() if c}
            summary = "A positive-example weight (negatives ÷ positives) for each label, from training counts."
        else:
            y = np.array([names[labels[i][0]] for i in rows])
            weights = {k: round(v, 4) for k, v in tabular.class_weights(y).items()}
            summary = "Balanced class weights computed from training counts. No rows are added or removed."
        return result | {"weights": weights, "summary": summary}
    if multilabel:
        raise _refuse("Random over- or undersampling is defined for single-label tasks. For multilabel, use class weights.")
    y = np.array([labels[i][0] for i in rows])
    chosen = tabular.resample(y, method, seed)
    after = {name: int(np.sum(y[chosen] == c)) for c, name in enumerate(names)}
    return result | {
        "after": after,
        "summary": f"Training rows: {len(y):,} → {len(chosen):,}. Validation and test are not resampled.",
    }


def _cells(frame: pd.DataFrame) -> list[list[str | None]]:
    def show(value):
        if isinstance(value, (float, np.floating)):
            return None if np.isnan(value) else f"{value:.4g}"
        return datasets.cell(value)

    return [[show(v) for v in row] for row in frame.itertuples(index=False, name=None)]


def _looks_like_identifier(name: str, values: pd.Series, categorical: bool) -> bool:
    present = values.dropna()
    if len(present) < 10 or present.nunique() < 0.95 * len(present):
        return False
    if categorical:
        return True
    # Measurements are often all different too, so numbers also need an id-like name and whole values.
    return bool(re.fullmatch(r"(?i)(.*[_ ])?(id|index|uuid)", name)) and bool((present == present.round()).all())


def _tabular(data: Data, steps: list[dict], rows: dict, labels, names, multilabel, seed, group_column) -> dict:
    s = catalog.by_id(steps)
    frame = data.table()
    targets = set(data.config.get("target_columns") or ["label"])
    types = {c["name"]: c["type"] for c in data.summary.get("columns") or [] if isinstance(c, dict)}
    free_text = {n for n, t in types.items() if t in ("text", "empty")}
    exclude = set(s["columns"]["params"]["exclude"])
    notes = {key: [] for key in s}
    unknown = exclude - set(frame.columns)
    if unknown:
        notes["columns"].append(f"Not in this dataset, ignored: {', '.join(sorted(unknown))}.")
    if free_text - targets:
        notes["columns"].append(f"Free-text or empty columns are not tabular features: {', '.join(sorted(free_text - targets))}.")
    exclude |= targets | free_text | ({group_column} if group_column else set())
    numeric, categorical = tabular.split_columns(frame, exclude)
    if not numeric and not categorical:
        raise _refuse("No feature columns are left.")
    features = tabular.prepare(frame, numeric, categorical)

    keep = tabular.drop_rows_mask(features, steps, numeric, categorical)
    kept = {part: r[keep[r]] for part, r in rows.items()}
    dropped = {part: int(len(rows[part]) - len(kept[part])) for part in rows}
    if not len(kept["train"]):
        raise _refuse("Dropping rows with missing values leaves no training rows.")
    train = kept["train"]
    if len(train) > FIT_LIMIT:
        train = np.sort(np.random.default_rng(seed).choice(train, FIT_LIMIT, replace=False))
        notes["columns"].append(f"This preview fits on a random {FIT_LIMIT:,} training rows. Training will use all of them.")
    X = features.iloc[train]
    identifiers = [c for c in numeric + categorical if _looks_like_identifier(c, X[c], c in categorical)]
    if identifiers:
        notes["columns"].insert(0, f"Possible identifiers, different in almost every training row: {', '.join(identifiers)}. "
                                   "A model can memorize these instead of learning; consider excluding them.")
    if multilabel and s["select"]["enabled"]:
        raise _refuse("Feature selection here scores one label per row, so it is not available for multilabel tasks.")
    y = None if multilabel else np.array([labels[i][0] for i in train])

    out_of_bounds = 0
    if s["outliers"]["enabled"] and numeric:
        p = s["outliers"]["params"]
        imputed = X[numeric].fillna(X[numeric].median())
        finder = tabular.OutlierClipper(p["method"], p["threshold"]).fit(imputed)
        outside = finder.outside(imputed)
        out_of_bounds = int(outside.sum())
        notes["outliers"] += [f"{n}: {int(c)} training values outside [{lo:.4g}, {hi:.4g}]"
                              for n, c, lo, hi in zip(numeric, outside.sum(axis=0), finder.low_, finder.high_) if c]
        if p["action"] == "remove":
            mask = ~outside.any(axis=1)
            if not mask.any():
                raise _refuse("Removing outlier rows would remove every training row. Raise the threshold.")
            X, y, train = X[mask], None if y is None else y[mask], train[mask]

    pipeline = tabular.build(steps, numeric, categorical)
    try:
        transformer = pipeline.named_steps["columns"]
        before_selection = transformer.fit_transform(X, y)
        if "select" in pipeline.named_steps:
            selector = pipeline.named_steps["select"]
            if selector.k > before_selection.shape[1]:
                notes["select"].append(f"Only {before_selection.shape[1]} features exist, so all are kept.")
                selector.set_params(k="all")
            output = selector.fit_transform(before_selection, y)
        else:
            output = before_selection
    except ValueError as error:
        message = str(error)
        if "variance threshold" in message:
            message = "The low-variance filter removes every column of one type. Lower the threshold."
        raise _refuse(message) from error
    names_in = numeric + categorical
    mid_names = list(transformer.get_feature_names_out())
    names_out = mid_names
    if "select" in pipeline.named_steps:
        names_out = [n for n, chosen in zip(mid_names, pipeline.named_steps["select"].get_support()) if chosen]

    summaries = {}
    summaries["columns"] = f"{len(numeric)} numeric and {len(categorical)} categorical features in."
    missing = X[names_in].isna().sum()
    missing = missing[missing > 0]
    if any(dropped.values()):
        summaries["missing"] = "Rows dropped: " + ", ".join(f"{n:,} {p}" for p, n in dropped.items()) + "."
    else:
        summaries["missing"] = f"{int(missing.sum()):,} missing training values filled in {len(missing)} column(s)."
        if numeric and s["missing"]["params"]["numeric"] != "knn":
            imputer = transformer.named_transformers_["numeric"].named_steps["impute"]
            notes["missing"] += [f"{n}: filled with {v:.4g}" for n, v in zip(numeric, imputer.statistics_) if n in missing]
    action = s["outliers"]["params"]["action"]
    summaries["outliers"] = (f"{out_of_bounds:,} training values outside the limits"
                             + {"clip": ", clipped.", "remove": "; their rows are removed from training.",
                                "report": "; left as they are."}[action])
    if categorical:
        width = sum(1 for n in mid_names if n not in numeric)
        summaries["encode"] = f"{len(categorical)} categorical column(s) → {width} feature(s)."
    else:
        summaries["encode"] = "There are no categorical columns."
    if s["variance"]["enabled"]:
        removed = []
        for branch, columns in (("numeric", numeric), ("categorical", categorical)):
            if columns:
                step_ = transformer.named_transformers_[branch].named_steps["variance"]
                removed.append(int((~step_.get_support()).sum()))
        summaries["variance"] = f"{sum(removed)} low-variance feature(s) removed."
    summaries["scale"] = f"{len([n for n in mid_names if n in numeric])} numeric feature(s) scaled with training statistics."
    summaries["select"] = f"{len(mid_names)} → {len(names_out)} features."

    shown = X.head(8)
    after = pd.DataFrame(np.asarray(output[:8]), columns=names_out)
    return {
        "summaries": summaries,
        "notes": notes,
        "rows": train,
        "dropped": dropped,
        "features_in": len(names_in),
        "features_out": len(names_out),
        "columns": names_in,
        "before": {"columns": names_in[:30], "rows": _cells(shown[names_in[:30]])},
        "after": {"columns": names_out[:30], "rows": _cells(after.iloc[:, :30])},
    }


def _text(data: Data, steps: list[dict], rows: dict, labels, names, multilabel, seed, offset: int) -> dict:
    documents = data.text()
    train = rows["train"]
    notes = {key: [] for key in catalog.by_id(steps)}
    if len(train) > FIT_LIMIT:
        train = np.sort(np.random.default_rng(seed).choice(train, FIT_LIMIT, replace=False))
        notes["vectorize"].append(f"This preview learns from a random {FIT_LIMIT:,} training texts.")
    vectorizer = text.build(steps)
    try:
        matrix = vectorizer.fit_transform(documents.iloc[train])
    except ValueError as error:
        raise _refuse(f"No vocabulary can be built with these settings: {error}") from error
    terms = vectorizer.get_feature_names_out()
    normalize = vectorizer.preprocessor

    def example(position: int) -> dict:
        raw = documents.iloc[position]
        row = vectorizer.transform([raw])
        top = sorted(zip(row.indices, row.data), key=lambda t: -t[1])[:12]
        return {
            "raw": raw[:1500],
            "normalized": normalize(raw)[:1500],
            "tokens": text.tokens(vectorizer, raw)[:60],
            "terms": [[str(terms[i]), round(float(v), 4)] for i, v in top],
            "label": ", ".join(names[c] for c in labels[position]),
        }

    changed = int((documents.iloc[train].map(normalize) != documents.iloc[train]).sum())
    unseen = None
    if len(rows["val"]):
        other = vectorizer.transform(documents.iloc[rows["val"]])
        unseen = int((other.getnnz(axis=1) == 0).sum())
    density = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    return {
        "summaries": {
            "normalize": f"{changed:,} of {len(train):,} training texts change. The raw text stays stored.",
            "tokenize": "Applied to every part in the same way.",
            "vectorize": f"Vocabulary of {len(terms):,} terms from training; {density:.2%} of the matrix is non-zero."
            + (f" {unseen:,} validation text(s) contain no known term." if unseen else ""),
        },
        "notes": notes,
        "rows": train,
        "features_in": 1,
        "features_out": len(terms),
        "vocabulary": [str(t) for t in terms[:100]],
        "examples": [example(i) for i in train[offset % max(1, len(train)):][:4]],
    }


def _url(picture: Image.Image) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class _Images:
    """Loads the pixels that go into the pipeline for one sample."""

    def __init__(self, data: Data, params: dict):
        self.data, self.region = data, params["region"]
        self.padding = params.get("padding", 5) / 100  # setups saved before this option used 5%
        self.instances = {}

    def __call__(self, position: int) -> Image.Image:
        sample = self.data.samples.iloc[position]
        if self.data.kind != "fashionpedia":
            with Image.open(self.data.folder / sample["rel_path"]) as source:
                source.thumbnail((2048, 2048))
                return source.convert("RGB")
        row = self.data.session.get(models.FashionpediaInstance, int(sample["id"]))
        raw = fashionpedia.read_image(self.data.summary["splits"][row.source_split]["images"], sample["rel_path"])
        if self.region == "mask":
            try:
                return fashionpedia.crop(raw, row.bbox_json, datasets._segmentation(self.data.version, row.segmentation_ref), True,
                                        self.padding)
            except ValueError:
                pass  # an unsupported mask falls back to the box
        return fashionpedia.crop(raw, row.bbox_json, padding=self.padding)


def _image(data: Data, steps: list[dict], rows: dict, labels, names, multilabel, seed, offset: int) -> dict:
    s = catalog.by_id(steps)
    load = _Images(data, s["input"]["params"])
    notes = {key: [] for key in s}
    train = rows["train"]
    try:
        def statistics():
            chosen = train
            if len(chosen) > STAT_IMAGES:
                chosen = np.sort(np.random.default_rng(seed).choice(chosen, STAT_IMAGES, replace=False))
                notes["normalize"].append(f"Mean and std come from a random {STAT_IMAGES} training images in this preview.")
            found = image.channel_statistics(image.geometry(load(i), steps) for i in chosen)
            return found | {"images": int(len(chosen))}

        normalization = image.normalization(steps, statistics)
        size = s["resize"]["params"]["size"]
        rng = np.random.default_rng(seed)
        examples = []
        for position in train[offset % len(train):][:4]:
            original = load(position)
            transformed = image.geometry(original, steps)
            preview = original.copy()
            preview.thumbnail((320, 320))
            examples.append({
                "label": ", ".join(names[c] for c in labels[position])[:200],
                "original_size": list(original.size),
                "before": _url(preview),
                "after": _url(transformed if size <= 320 else transformed.resize((320, 320))),
                "augmented": [_url(image.augment(transformed, steps, rng).resize((160, 160))) for _ in range(3)]
                if s["augment"]["enabled"] else [],
            })
    except (OSError, FileNotFoundError, KeyError) as error:
        raise AppError(409, "images_unavailable", "The image files for this dataset cannot be read.") from error

    mode, method = s["channels"]["params"]["mode"], s["resize"]["params"]["method"]
    evaluation = [f"{mode.upper()} channels", f"{method.replace('_', ' ')} to {size}×{size}",
                  f"÷255, then (x − {normalization['mean']}) ÷ {normalization['std']}"]
    augmentations = [f"{k} {v}" for k, v in s["augment"]["params"].items() if v] if s["augment"]["enabled"] else []
    return {
        "summaries": {
            "input": "Box or mask crop of each instance." if data.kind == "fashionpedia" else "Whole images (the crop choice applies to Fashionpedia).",
            "channels": "3 channels out.",
            "resize": f"Every image becomes {size}×{size}.",
            "augment": f"{len(augmentations)} random change(s), training only." if augmentations else "Off.",
            "normalize": f"mean {normalization['mean']}, std {normalization['std']}",
        },
        "notes": notes,
        "rows": train,
        "features_in": None,
        "features_out": size * size * 3,
        "normalization": normalization,
        "transforms": {"training": evaluation[:2] + augmentations + evaluation[2:], "evaluation": evaluation},
        "examples": examples,
    }


def preview(data: Data, split_id: str, chosen: list[dict], offset: int = 0) -> dict:
    split = splits.require(data, split_id)
    steps = catalog.resolve(modality_of(data), chosen)
    field = data.field(split.summary_json["field"])
    labels, names = data.labels(field)
    multilabel = field.kind == "multi"
    rows = {part: splits.positions(data, split_id, part) for part in splits.PARTS}
    seed = int(split.config_json["seed"])
    if data.kind == "tabular":
        result = _tabular(data, steps, rows, labels, names, multilabel, seed, split.config_json.get("group_column"))
    elif data.kind == "text":
        result = _text(data, steps, rows, labels, names, multilabel, seed, offset)
    else:
        result = _image(data, steps, rows, labels, names, multilabel, seed, offset)
    fitted_rows = result.pop("rows")
    s = catalog.by_id(steps)
    balance = _imbalance(s["imbalance"], labels, names, fitted_rows, multilabel, seed)
    result["summaries"]["imbalance"] = balance.pop("summary")
    return result | {
        "steps": steps,
        "classes": balance,
        "fitted_on": {"part": "train", "samples": int(len(fitted_rows))},
        "parts": {part: int(len(r)) for part, r in rows.items()},
    }
