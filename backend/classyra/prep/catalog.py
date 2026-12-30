"""The steps of each pipeline, in the order they run, and their parameters.

The order is fixed on purpose: it is the order in which the steps are statistically sound.
"""

from classyra.errors import AppError


def select(name, label, default, options):
    return {"name": name, "label": label, "type": "select", "default": default,
            "options": [{"value": v, "label": t} for v, t in options]}


def number(name, label, default, lo, hi, integer=False):
    return {"name": name, "label": label, "type": "number", "default": default, "min": lo, "max": hi, "integer": integer}


def flag(name, label, default=False):
    return {"name": name, "label": label, "type": "boolean", "default": default}


def step(key, name, help_text, params, enabled=True, required=False, learns=False):
    return {"id": key, "name": name, "help": help_text, "params": params, "enabled": enabled,
            "required": required, "learns": learns}


IMBALANCE = step(
    "imbalance", "Class imbalance", "Applied to the training part only, never to validation or test.",
    [select("method", "Method", "class_weight", [
        ("class_weight", "Weight classes (balanced)"), ("oversample", "Random oversampling"),
        ("undersample", "Random undersampling")])], enabled=False, learns=True)

STEPS = {
    "tabular": [
        step("columns", "Columns", "Leave out identifiers and columns that would not be known at prediction time.",
             [{"name": "exclude", "label": "Excluded columns", "type": "columns", "default": []}], required=True),
        step("missing", "Missing values", "Fill values are computed from the training part.",
             [select("numeric", "Numbers", "median", [("median", "Median"), ("mean", "Mean"), ("mode", "Most frequent"),
                     ("constant", "A constant"), ("knn", "Nearest neighbours (5)"), ("drop_rows", "Drop rows")]),
              number("numeric_constant", "Constant for numbers", 0, -1e12, 1e12),
              select("categorical", "Categories", "mode", [("mode", "Most frequent"), ("constant", "A “missing” category"),
                     ("drop_rows", "Drop rows")])], required=True, learns=True),
        step("outliers", "Outliers", "Limits are computed from the training part.",
             [select("method", "Rule", "iqr", [("iqr", "Interquartile range"), ("zscore", "Standard deviations")]),
              number("threshold", "Threshold (IQR multiples or z)", 1.5, 0.1, 20),
              select("action", "Action", "clip", [("clip", "Clip to the limits"),
                     ("remove", "Remove training rows"), ("report", "Only count them")])], enabled=False, learns=True),
        step("encode", "Categorical encoding", "Categories unseen in training are handled, not invented.",
             [select("method", "Method", "onehot", [("onehot", "One-hot"), ("ordinal", "Ordinal (sorted order)"),
                     ("frequency", "Training frequency")]),
              number("max_categories", "Most one-hot categories per column", 50, 2, 1000, True)],
             required=True, learns=True),
        step("variance", "Low-variance filter", "Removes columns that barely change, measured before scaling.",
             [number("threshold", "Variance at or below", 0, 0, 1e12)], enabled=False, learns=True),
        step("scale", "Scaling", "Applied to numeric columns.",
             [select("method", "Method", "standard", [("standard", "Standard (mean 0, sd 1)"),
                     ("minmax", "Min-max (0 to 1)"), ("robust", "Robust (median, IQR)")])], learns=True),
        step("select", "Feature selection", "Scores are computed against training labels only. Single-label tasks only.",
             [select("score", "Score", "f_classif", [("f_classif", "ANOVA F"), ("mutual_info", "Mutual information")]),
              number("k", "Features to keep", 10, 1, 10000, True)], enabled=False, learns=True),
        IMBALANCE,
    ],
    "text": [
        step("normalize", "Normalization", "The raw text is always kept as it is.",
             [flag("unicode", "Unicode normalization (NFKC)"), flag("lowercase", "Lowercase"),
              flag("strip_urls", "Remove web addresses"), flag("strip_numbers", "Remove numbers"),
              flag("strip_punctuation", "Remove punctuation")], required=True),
        step("tokenize", "Tokenization", "How text is cut into pieces.",
             [select("method", "Tokens", "word", [("word", "Words"), ("whitespace", "Split at spaces"),
                     ("char", "Character 3 to 5-grams")]),
              flag("stop_words", "Remove English stop words")], required=True),
        step("vectorize", "Vectorization", "The vocabulary and weights are learned from the training part.",
             [select("method", "Weighting", "tfidf", [("tfidf", "TF-IDF"), ("counts", "Counts"), ("binary", "Presence")]),
              number("ngram_max", "Longest word n-gram", 1, 1, 4, True),
              number("min_df", "Minimum documents", 1, 1, 100000, True),
              number("max_df", "Maximum document share", 1.0, 0.05, 1.0),
              number("max_features", "Vocabulary limit", 20000, 10, 500000, True),
              flag("sublinear", "Sublinear term frequency (TF-IDF)")], required=True, learns=True),
        IMBALANCE,
    ],
    "image": [
        step("input", "Input region", "Fashionpedia samples are annotated instances inside a source image.",
             [select("region", "Fashionpedia crop", "bbox", [("bbox", "Bounding box"), ("mask", "Mask on grey")]),
              number("padding", "Margin around the box (% of its size)", 5, 0, 100)],
             required=True),
        step("channels", "Channels", "",
             [select("mode", "Color", "rgb", [("rgb", "RGB"), ("grayscale", "Grayscale (3 equal channels)")])], required=True),
        step("resize", "Resize and crop", "Validation and test always use this, with nothing random.",
             [number("size", "Output side in pixels", 224, 16, 1024, True),
              select("method", "Method", "pad", [("pad", "Fit and pad (keeps the whole item)"),
                     ("center_crop", "Resize shorter side, crop center"), ("stretch", "Stretch")])], required=True),
        step("augment", "Augmentation (training only)", "Random changes made while training. Never applied to validation or test.",
             [flag("hflip", "Horizontal flip", True), number("rotation", "Rotation up to (degrees)", 10, 0, 45),
              number("brightness", "Brightness change", 0.15, 0, 0.8), number("contrast", "Contrast change", 0.15, 0, 0.8)],
             enabled=False),
        step("normalize", "Normalization", "Applied to pixel values divided by 255.",
             [select("method", "Method", "scale", [("scale", "0 to 1"), ("imagenet", "ImageNet mean and std"),
                     ("train", "Mean and std of the training images")])], required=True, learns=True),
        IMBALANCE,
    ],
}


def resolve(modality: str, chosen: list[dict]) -> list[dict]:
    """Complete and validate a configuration: every step, in order, with every parameter."""
    given = {item["id"]: item for item in chosen}
    unknown = set(given) - {s["id"] for s in STEPS[modality]}
    if unknown:
        raise AppError(422, "unknown_step", f"There is no {modality} step called {', '.join(sorted(unknown))}.")
    result = []
    for spec in STEPS[modality]:
        item = given.get(spec["id"], {})
        params = item.get("params", {})
        extra = set(params) - {p["name"] for p in spec["params"]}
        if extra:
            raise AppError(422, "unknown_parameter", f"{spec['name']} has no parameter {', '.join(sorted(extra))}.")
        values = {}
        for p in spec["params"]:
            value = params.get(p["name"], p["default"])
            ok = True
            if p["type"] == "select":
                ok = value in [o["value"] for o in p["options"]]
            elif p["type"] == "boolean":
                ok = isinstance(value, bool)
            elif p["type"] == "columns":
                ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
            else:
                ok = (isinstance(value, (int, float)) and not isinstance(value, bool) and p["min"] <= value <= p["max"]
                      and (not p["integer"] or value == int(value)))
                if ok:
                    value = int(value) if p["integer"] else float(value)
            if not ok:
                raise AppError(422, "bad_parameter", f"{spec['name']}: “{p['label']}” has a value that is not allowed.")
            values[p["name"]] = value
        enabled = True if spec["required"] else bool(item.get("enabled", spec["enabled"]))
        result.append({"id": spec["id"], "enabled": enabled, "params": values})
    return result


def by_id(steps: list[dict]) -> dict[str, dict]:
    return {s["id"]: s for s in steps}
