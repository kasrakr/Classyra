"""Turns samples into tensors. Everything learned here comes from training rows only.

The learned state (vocabulary, pixel statistics, fitted table transformer) is what inference needs to repeat
exactly the same preprocessing.
"""

from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

from classyra.ml.problem import MATRIX_LIMIT, densify, refuse
from classyra.prep import catalog, image, tabular, text

STAT_IMAGES = 2000
CACHE_BYTES = 1024**3
PAD, UNKNOWN = 0, 1


def fit(found, positions: np.ndarray) -> dict:
    """Learns the preprocessing state from the given training rows."""
    if found.modality == "tabular":
        pipeline = tabular.build(found.steps, found.numeric, found.categorical)
        X, y = found.frame.iloc[positions], None if found.multilabel else found.y[positions]
        if "select" in pipeline.named_steps:
            width = pipeline.named_steps["columns"].fit_transform(X, y).shape[1]
            if pipeline.named_steps["select"].k > width:
                pipeline.named_steps["select"].set_params(k="all")
        features = densify(pipeline.fit_transform(X, y)).shape[1]
        if len(found.data) * features * 4 > MATRIX_LIMIT:
            raise refuse("The feature matrix would not fit in memory. Reduce the columns or set a row limit.")
        return {"transformer": pipeline, "features": int(features)}
    if found.modality == "text":
        settings = catalog.by_id(found.steps)
        if settings["tokenize"]["params"]["method"] == "char":
            raise refuse("Sequence models read words. Choose word or whitespace tokens.")
        options = settings["vectorize"]["params"]
        analyze = _analyzer(found.steps)
        counts, documents = Counter(), Counter()
        for document in found.documents.iloc[positions]:
            tokens = analyze(document)
            counts.update(tokens)
            documents.update(set(tokens))
        most = options["max_df"] * len(positions)
        kept = [t for t, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                if options["min_df"] <= documents[t] <= most][: options["max_features"]]
        if not kept:
            raise refuse("No vocabulary can be built from the training texts with these settings.")
        return {"tokens": kept, "vocabulary": len(kept) + 2, "max_length": int(found.params["max_length"]),
                "steps": found.steps}
    chosen = positions
    if len(chosen) > STAT_IMAGES:
        chosen = np.sort(np.random.default_rng(found.seed).choice(chosen, STAT_IMAGES, replace=False))
    normalization = image.normalization(
        found.steps, lambda: image.channel_statistics(image.geometry(found.load(int(i)), found.steps) for i in chosen))
    return {"normalization": normalization, "size": int(found.size), "steps": found.steps}


def _analyzer(steps: list[dict]):
    single = [s if s["id"] != "vectorize" else s | {"params": s["params"] | {"ngram_max": 1}} for s in steps]
    return text.build(single).build_analyzer()


def shape(state: dict) -> dict:
    """What an architecture needs to know about its input."""
    return {k: state[k] for k in ("features", "vocabulary", "size", "max_length") if k in state}


def targets(found, positions: np.ndarray) -> torch.Tensor:
    y = found.y[positions]
    if found.task == "multilabel":
        return torch.from_numpy(y.astype(np.float32))
    if found.task == "binary":
        return torch.from_numpy((y == found.positive).astype(np.float32)).unsqueeze(1)
    return torch.from_numpy(y.astype(np.int64))


class Rows(Dataset):
    """Tabular features or token ids, held in memory."""

    def __init__(self, inputs: torch.Tensor, y: torch.Tensor):
        self.inputs, self.y = inputs, y

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        return self.inputs[i], self.y[i]


class Pictures(Dataset):
    """Images, read when needed. Augmentation is random every time and only used for training."""

    def __init__(self, found, state: dict, positions: np.ndarray, y: torch.Tensor, cache: dict, augment: bool):
        self.found, self.state, self.positions, self.y, self.cache = found, state, positions, y, cache
        self.rng = np.random.default_rng(found.seed + 1) if augment and found.augment else None
        values = state["normalization"]
        self.mean = torch.tensor(values["mean"], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(values["std"], dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        position = int(self.positions[i])
        picture = self.cache.get(position)
        if picture is None:
            picture = image.geometry(self.found.load(position), self.state["steps"])
            if (len(self.cache) + 1) * self.state["size"] ** 2 * 3 <= CACHE_BYTES:
                self.cache[position] = picture
        if self.rng is not None:
            picture = image.augment(picture, self.state["steps"], self.rng)
        pixels = torch.from_numpy(np.array(picture, dtype=np.uint8)).permute(2, 0, 1).float() / 255
        return (pixels - self.mean) / self.std, self.y[i]


def encode(state: dict, documents) -> torch.Tensor:
    analyze = _analyzer(state["steps"])
    index = {token: i + 2 for i, token in enumerate(state["tokens"])}
    ids = np.zeros((len(documents), state["max_length"]), dtype=np.int64)
    for row, document in enumerate(documents):
        found = [index.get(t, UNKNOWN) for t in analyze(document)[: state["max_length"]]]
        ids[row, : len(found)] = found or []
    return torch.from_numpy(ids)


def dataset(found, state: dict, positions: np.ndarray, cache: dict, augment: bool = False) -> Dataset:
    positions = np.asarray(positions)
    y = targets(found, positions)
    if found.modality == "tabular":
        matrix = densify(state["transformer"].transform(found.frame.iloc[positions]))
        return Rows(torch.from_numpy(np.asarray(matrix, dtype=np.float32)), y)
    if found.modality == "text":
        return Rows(encode(state, found.documents.iloc[positions].tolist()), y)
    return Pictures(found, state, positions, y, cache, augment)
