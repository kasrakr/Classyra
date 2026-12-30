"""A saved run's model, ready to score dataset rows or new input with the same preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from classyra.db import models
from classyra.errors import AppError
from classyra.dl import registry as architectures
from classyra.ml import artifacts, features, problem
from classyra.prep import image, tabular
from classyra.services import training
from classyra.services.frames import Data

DEEP_BATCH = 64


class Model:
    def __init__(self, session, run: models.ExperimentRun, root: Path):
        files = {a.kind: (a.rel_path, a.sha256) for a in training.artifacts_of(session, run.id)}
        if "model" not in files:
            raise AppError(409, "artifact_missing", "This run has no saved model.")
        self.run, self.config = run, run.config_json
        self.deep = run.model_key in architectures.MODELS
        self.sha256 = files["model"][1]
        self.pipeline = self.predictor = None
        if self.deep:
            from classyra.dl import checkpoint

            device = self._device((run.env_json or {}).get("device", "cpu"))
            self.predictor = checkpoint.load(root, files["model"], files.get("preprocessor"), device)
            content = self.predictor.content
            self.classes, self.task = content["classes"], content["task"]
            self.positive, self.modality = content["positive"], content["modality"]
        else:
            bundle = artifacts.load(root, *files["model"])
            self.pipeline, self.normalization = bundle["pipeline"], bundle["normalization"]
            self.classes, self.task = bundle["classes"], bundle["task"]
            self.positive, self.modality = bundle["positive"], bundle["modality"]
        self.multilabel = self.task == "multilabel"

    @staticmethod
    def _device(wanted: str) -> str:
        """A model trained on a GPU still loads on a computer without one."""
        import torch

        return "cuda" if wanted == "cuda" and torch.cuda.is_available() else "cpu"

    def open(self, session):
        """The dataset and split of the run, refused if they changed since it was trained."""
        data = Data(session, self.config["dataset_id"])
        if self.deep:
            from classyra.dl.problem import DeepProblem

            found = DeepProblem(data, self.config["split_id"], self.config)
        else:
            found = problem.Problem(data, self.config["split_id"], self.config, statistics=self.normalization)
        if data.version.fingerprint != self.run.dataset_fingerprint or found.split.fingerprint != self.run.split_fingerprint:
            raise AppError(409, "data_changed", "The dataset or split is not the one this model was trained with.")
        if found.classes != self.classes:
            raise AppError(409, "data_changed", "The classes differ from the ones this model knows.")
        return found

    # ---- scoring ----

    def _logits(self, dataset, stop=lambda: None):
        from classyra.dl import trainer

        size = (self.config.get("training") or {}).get("batch_size", DEEP_BATCH)
        return trainer.outputs(self.predictor.logits(dataset, size, stop), self.task, self.positive) + (True,)

    def on_rows(self, found, positions, on_progress=None, stop=lambda: None):
        """(predictions, scores per class or None, whether they are probabilities) for dataset rows."""
        if self.deep:
            from classyra.dl import data

            return self._logits(data.dataset(found, self.predictor.state, positions, {}), stop)
        return problem.predict(self.pipeline, found.inputs(positions, on_progress), len(self.classes), self.multilabel)

    def columns(self) -> tuple[list[str], list[str]]:
        """(numeric, categorical) input columns of a table model."""
        transformer = self.predictor.state["transformer"] if self.deep else self.pipeline
        found = {name: list(cols) for name, _, cols in transformer.named_steps["columns"].transformers_
                 if name != "remainder"}
        return found.get("numeric", []), found.get("categorical", [])

    def categories(self) -> dict[str, list[str]]:
        """The values seen in training, where the encoder keeps them."""
        transformer = self.predictor.state["transformer"] if self.deep else self.pipeline
        columns = transformer.named_steps["columns"]
        _, categorical = self.columns()
        branch = columns.named_transformers_.get("categorical") if categorical else None
        if branch is None:
            return {}
        encoder = branch.named_steps["encode"]
        if hasattr(encoder, "categories_"):
            names = columns.transformers_[[n for n, _, _ in columns.transformers_].index("categorical")][2]
            if len(encoder.categories_) == len(names):
                return {n: [str(v) for v in values][:200] for n, values in zip(names, encoder.categories_)}
        if hasattr(encoder, "tables_"):
            return {n: sorted(map(str, table))[:200] for n, table in zip(categorical, encoder.tables_)}
        return {}

    def on_frame(self, frame: pd.DataFrame):
        """A table already in the form `tabular.prepare` gives."""
        if self.deep:
            import torch

            from classyra.dl.data import Rows
            from classyra.ml.problem import densify

            matrix = np.asarray(densify(self.predictor.state["transformer"].transform(frame)), dtype=np.float32)
            return self._logits(Rows(torch.from_numpy(matrix), torch.zeros(len(matrix))))
        return problem.predict(self.pipeline, frame, len(self.classes), self.multilabel)

    def on_texts(self, texts: list[str]):
        if self.deep:
            import torch

            from classyra.dl.data import Rows, encode

            return self._logits(Rows(encode(self.predictor.state, texts), torch.zeros(len(texts))))
        return problem.predict(self.pipeline, pd.Series(texts), len(self.classes), self.multilabel)

    def pixels(self, picture: Image.Image):
        """(the picture as a deep model sees it, its normalized tensor)."""
        import torch

        state = self.predictor.state
        mean = torch.tensor(state["normalization"]["mean"], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(state["normalization"]["std"], dtype=torch.float32).view(3, 1, 1)
        made = image.geometry(picture, state["steps"])
        values = torch.from_numpy(np.array(made, dtype=np.uint8)).permute(2, 0, 1).float() / 255
        return made, (values - mean) / std

    def on_images(self, pictures: list[Image.Image]):
        if self.deep:
            import torch

            from classyra.dl.data import Rows

            blocks = [self.pixels(picture)[1] for picture in pictures]
            return self._logits(Rows(torch.stack(blocks), torch.zeros(len(blocks))))
        kind = self.config.get("representation") or "hog_color"
        matrix = np.stack([features.extract(image.geometry(p, self.config["steps"]), kind, self.normalization)
                           for p in pictures])
        return problem.predict(self.pipeline, matrix, len(self.classes), self.multilabel)


def prepare_table(model: Model, frame: pd.DataFrame) -> pd.DataFrame:
    """Checks new rows against the trained columns and puts them in the expected form."""
    numeric, categorical = model.columns()
    missing = [c for c in numeric + categorical if c not in frame.columns]
    if missing:
        raise AppError(422, "schema_mismatch", f"These columns are missing: {', '.join(missing[:10])}.")
    frame = frame.reset_index(drop=True).copy()
    for name in numeric:
        raw = frame[name].map(lambda v: np.nan if v is None or (isinstance(v, str) and not v.strip()) else v)
        converted = pd.to_numeric(raw, errors="coerce")
        bad = np.flatnonzero((converted.isna() & raw.notna()).to_numpy())
        if len(bad):
            raise AppError(422, "schema_mismatch",
                           f"Column “{name}” needs numbers; row {bad[0] + 1} has “{str(raw.iloc[bad[0]])[:40]}”.")
        frame[name] = converted
    for name in categorical:
        frame[name] = frame[name].map(lambda v: None if isinstance(v, str) and not v.strip() else v)
    return tabular.prepare(frame, numeric, categorical)
