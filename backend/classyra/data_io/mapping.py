"""Turn the user's target choice into one list of labels per row, and explain bad choices."""

from collections import Counter

import pandas as pd

TRUE, FALSE = {"1", "true", "yes", "1.0"}, {"0", "false", "no", "0.0"}


def apply_mapping(frame: pd.DataFrame, modality: str, config: dict) -> dict:
    """Returns labels per row (None when the row has no label), errors and warnings."""
    errors: list[str] = []
    warnings: list[str] = []
    task = config.get("task_type")
    targets = config.get("target_columns") or []
    texts = config.get("text_columns") or []
    delimiter = config.get("delimiter") or None
    empty = {"labels": [], "errors": errors, "warnings": warnings, "distribution": {}, "labeled": 0}

    if task not in ("binary", "multiclass", "multilabel"):
        errors.append("Choose a classification task type.")
    if not targets:
        errors.append("Choose at least one target column.")
    missing = [c for c in [*targets, *texts] if c not in frame.columns]
    if missing:
        errors.append(f"These columns do not exist: {', '.join(missing)}.")
    if modality == "text":
        if not texts:
            errors.append("Choose at least one text column.")
        if set(texts) & set(targets):
            errors.append("A column cannot be both the text and the target.")
    elif modality == "tabular" and not errors and not set(frame.columns) - set(targets):
        errors.append("No feature columns are left once the targets are removed.")
    if task in ("binary", "multiclass") and len(targets) > 1:
        errors.append(f"A {task} task has one target column.")
    if errors:
        return empty

    if task == "multilabel" and len(targets) > 1:
        # Indicator columns: one 0/1 column per label.
        flags = {}
        for name in targets:
            values = frame[name].map(lambda v: None if not isinstance(v, str) else v.strip().lower())
            bad = sorted({v for v in values.dropna() if v not in TRUE | FALSE})[:3]
            if bad:
                errors.append(f"“{name}” is not a 0/1 indicator; found {', '.join(map(repr, bad))}.")
            flags[name] = values
        if errors:
            return empty
        labels = []
        for row in range(len(frame)):
            if any(flags[n].iat[row] is None for n in targets):
                labels.append(None)  # unknown is not the same as absent
            else:
                labels.append([n for n in targets if flags[n].iat[row] in TRUE])
    else:
        column = frame[targets[0]]
        is_list = column.map(lambda v: isinstance(v, list)).any()
        if task == "multilabel" and not is_list and not delimiter:
            errors.append("For one multilabel column, give the character that separates its labels.")
            return empty
        if task != "multilabel" and is_list:
            errors.append(f"“{targets[0]}” holds lists. Use the multilabel task.")
            return empty

        def read(value):
            if isinstance(value, list):
                parts = value
            elif not isinstance(value, str):
                return None
            elif task == "multilabel":
                parts = value.split(delimiter)
            else:
                parts = [value]
            return list(dict.fromkeys(p.strip() for p in parts if p.strip())) or None

        labels = [read(value) for value in column]

    labeled = [row for row in labels if row is not None]
    counts = Counter(label for row in labeled for label in row)
    unlabeled = len(labels) - len(labeled)
    if unlabeled:
        warnings.append(f"{unlabeled:,} rows have no label and are left out of the sample index.")
    classes = len(counts)
    if not labeled:
        errors.append("No row has a label.")
    elif task == "binary" and classes != 2:
        errors.append(f"A binary task needs exactly 2 classes; this target has {classes:,}.")
    elif task == "multiclass" and classes < 2:
        errors.append("A multiclass task needs at least 2 classes; this target has 1.")
    elif task == "multiclass" and classes == 2:
        warnings.append("The target has only 2 classes; a binary task may fit better.")
    elif task == "multilabel" and classes < 2:
        errors.append("A multilabel task needs at least 2 different labels.")
    if classes > 20 and classes > 0.5 * max(len(labeled), 1):
        errors.append(
            f"{classes:,} different values in {len(labeled):,} rows: this looks like an ID or a continuous "
            "number, not a class label."
        )
    rare = sum(1 for n in counts.values() if n < 2)
    if rare and not errors:
        warnings.append(f"{rare:,} classes have only one example, so they cannot appear in every split.")
    if counts and not errors and max(counts.values()) >= 10 * min(counts.values()):
        warnings.append("Classes are strongly imbalanced (10 to 1 or more).")
    return {
        "labels": labels,
        "errors": errors,
        "warnings": warnings,
        "distribution": dict(counts.most_common()),
        "labeled": len(labeled),
    }
