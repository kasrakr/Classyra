"""Create, describe and load saved splits."""

import hashlib
import json

import numpy as np
import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from classyra.db import models
from classyra.errors import AppError
from classyra.prep.splits import assign
from classyra.services.frames import Data

PARTS = ["train", "val", "test"]


def _refuse(detail: str) -> AppError:
    return AppError(422, "invalid_split", detail)


def _codes(values) -> np.ndarray:
    """One integer per distinct value; each missing value stands alone."""
    codes = pd.factorize(pd.Series(values))[0].astype(np.int64)
    missing = codes < 0
    codes[missing] = codes.max(initial=0) + 1 + np.arange(missing.sum())
    return codes


def _merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union of two groupings: samples that share a value in either stay together."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in zip(a.tolist(), b.tolist()):
        parent[find(("a", x))] = find(("b", y))
    return _codes([str(find(("a", x))) for x in a.tolist()])


def _groups(data: Data, config: dict, warnings: list[str]) -> tuple[np.ndarray, str | None]:
    """Returns (group code per sample, a description of what is grouped or None)."""
    groups = np.arange(len(data))
    described = []
    grouped_strategy = config["strategy"] in ("group", "stratified_group")
    if data.kind == "fashionpedia":
        groups = _codes(data.samples["group_key"])
        described.append("source image")
    elif config.get("group_column"):
        if data.kind == "image":
            raise _refuse("Image folders have no group column.")
        frame = data.table()
        if config["group_column"] not in frame.columns:
            raise _refuse(f"There is no column called {config['group_column']}.")
        groups = _codes(frame[config["group_column"]].astype("string"))
        described.append(f"column “{config['group_column']}”")
    elif grouped_strategy:
        raise _refuse("A group split needs a group column. Choose one, or use a random or stratified split.")

    if config["keep_duplicates"] and data.kind != "fashionpedia":
        if data.kind == "image":
            keys = [(m or {}).get("sha256") for m in data.samples["meta"]]
        elif data.kind == "text":
            keys = data.text().tolist()
        else:
            targets = set(data.config.get("target_columns") or ["label"])
            frame = data.table()
            features = frame[[c for c in frame.columns if c not in targets]].astype("string")
            keys = pd.util.hash_pandas_object(features, index=False).tolist() if features.shape[1] else list(groups)
        duplicates = _codes(keys)
        repeated = len(duplicates) - len(np.unique(duplicates))
        if repeated:
            warnings.append(f"{repeated:,} samples are exact repeats of another; each set of copies stays in one part.")
            groups = _merge(groups, duplicates)
            described.append("identical content")
    return groups, " and ".join(described) or None


def compute(data: Data, config: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns (part per sample, fold per sample or -1, summary)."""
    ratios = [float(r) for r in config["ratios"]]
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise _refuse("Give three shares for train, validation and test that add up to 100%.")
    if ratios[0] <= 0 or ratios[2] <= 0:
        raise _refuse("Training and test both need a share above zero.")
    strategy = config["strategy"]
    if data.kind == "fashionpedia" and strategy in ("random", "stratified"):
        raise _refuse(
            "Fashionpedia instances from one source image must stay together. "
            "Use a group, stratified group or predefined split."
        )
    field = data.field(config.get("field"))
    labels, names = data.labels(field)
    multilabel = field.kind == "multi"
    warnings: list[str] = []
    groups, grouped_by = _groups(data, config, warnings)
    stratify = strategy in ("stratified", "stratified_group") or (strategy == "predefined" and not multilabel)
    active = sum(r > 0 for r in ratios)

    if strategy in ("stratified", "stratified_group"):
        units: dict[int, set] = {}
        for group, row in zip(groups, labels):
            for c in row:
                units.setdefault(c, set()).add(group)
        rare = [names[c] for c, members in units.items() if len(members) < active]
        if rare:
            message = (f"{len(rare)} class(es) have fewer than {active} independent samples, for example “{rare[0]}”.")
            if strategy == "stratified" and not multilabel:
                raise _refuse(message + " They cannot appear in every part. Use a random split or gather more data.")
            warnings.append(message + " They will be missing from some parts.")
        if multilabel:
            warnings.append("Multilabel stratification is approximate: it balances labels one at a time, rarest first.")

    seed = int(config["seed"])
    if strategy == "predefined":
        source = data.samples["source_split"].to_numpy(dtype=object)
        if not any(s is not None for s in source):
            raise _refuse("This dataset has no predefined train/validation/test split.")
        parts = np.zeros(len(data), dtype=int)
        if data.kind == "fashionpedia":
            parts[source == "val"] = 2
            warnings.append("The official validation images are used as the test set; validation comes from official training images.")
        else:
            parts[source == "val"] = 1
            parts[source == "test"] = 2
        # A group present in two official parts would leak, so all of it goes to the later part.
        highest = pd.Series(parts).groupby(groups).transform("max").to_numpy().copy()
        moved = int((highest != parts).sum())
        if moved:
            warnings.append(f"{moved:,} samples moved so that no group spans two parts.")
        parts = highest
        carve = [p for p in (1, 2) if ratios[p] > 0 and not (parts == p).any()]
        if carve:
            pool = np.flatnonzero(parts == 0)
            chosen = [0, *carve]
            picked = assign(groups[pool], [labels[i] for i in pool] if stratify else None,
                            [ratios[p] for p in chosen], seed)
            parts[pool] = np.asarray(chosen)[picked]
    else:
        parts = assign(groups, labels if stratify else None, ratios, seed)

    for p, name in enumerate(PARTS):
        if ratios[p] > 0 and not (parts == p).any():
            label = {"train": "training", "val": "validation", "test": "test"}[name]
            raise _refuse(f"The {label} part would be empty: there are too few independent samples or groups.")

    folds = np.full(len(data), -1)
    k = int(config.get("folds") or 0)
    if k:
        train = np.flatnonzero(parts == 0)
        if len(np.unique(groups[train])) < k:
            raise _refuse(f"Cross-validation with {k} folds needs at least {k} independent training samples or groups.")
        folds[train] = assign(groups[train], [labels[i] for i in train] if stratify else None, [1 / k] * k, seed + 1)

    summary = {
        "total": len(data),
        "field": field.name,
        "multilabel": multilabel,
        "grouped_by": grouped_by,
        "classes": names,
        "parts": {},
        "folds": [int((folds == f).sum()) for f in range(k)],
        "warnings": warnings,
    }
    for p, name in enumerate(PARTS):
        rows = np.flatnonzero(parts == p)
        counts = np.bincount([c for i in rows for c in labels[i]], minlength=len(names))
        summary["parts"][name] = {
            "samples": int(len(rows)),
            "groups": int(len(np.unique(groups[rows]))),
            "labels": [int(c) for c in counts],
        }
    present = [name for name in PARTS if summary["parts"][name]["samples"]]
    for name in present:
        missing = [n for n, c in zip(names, summary["parts"][name]["labels"]) if not c]
        if missing:
            warnings.append(f"The {name} part has no example of {len(missing)} class(es), for example “{missing[0]}”.")
    spanning = int((pd.Series(parts).groupby(groups).nunique() > 1).sum())
    if spanning:  # cannot happen; checked rather than assumed
        raise AppError(500, "leak_detected", f"{spanning} groups were divided between parts.")
    summary["groups_divided"] = spanning
    return parts, folds, summary


def create(session: Session, dataset_id: str, name: str, config: dict) -> models.SplitSet:
    data = Data(session, dataset_id)
    parts, folds, summary = compute(data, config)
    digest = hashlib.sha256(
        json.dumps([data.version.fingerprint, config], sort_keys=True).encode() + parts.tobytes() + folds.tobytes()
    ).hexdigest()
    split = models.SplitSet(version_id=data.version.id, name=name, config_json=config,
                            summary_json=summary, fingerprint=digest)
    session.add(split)
    session.flush()
    ids = data.samples["id"].tolist()
    for start in range(0, len(ids), 5000):
        session.execute(insert(models.SplitAssignment), [
            {"split_set_id": split.id, "sample_id": ids[i], "part": PARTS[parts[i]],
             "fold": None if folds[i] < 0 else int(folds[i])}
            for i in range(start, min(start + 5000, len(ids)))
        ])
    return split


def listing(session: Session, version_id: str) -> list[models.SplitSet]:
    query = select(models.SplitSet).where(models.SplitSet.version_id == version_id)
    return list(session.scalars(query.order_by(models.SplitSet.created_at.desc())))


def require(data: Data, split_id: str) -> models.SplitSet:
    split = data.session.get(models.SplitSet, split_id)
    if split is None or split.version_id != data.version.id:
        raise AppError(404, "split_not_found", "No split of this dataset has this ID.")
    return split


def positions(data: Data, split_id: str, part: str) -> np.ndarray:
    """Sample positions belonging to one part of a saved split."""
    require(data, split_id)
    query = select(models.SplitAssignment.sample_id).where(
        models.SplitAssignment.split_set_id == split_id, models.SplitAssignment.part == part
    )
    wanted = set(data.session.scalars(query))
    return np.flatnonzero(data.samples["id"].isin(wanted).to_numpy())
