"""The actual rows of a registered dataset, as pandas objects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from classyra.db import models
from classyra.errors import AppError
from classyra.services import datasets


class Data:
    """One dataset version. Positions 0..n-1 follow sample order."""

    def __init__(self, session: Session, dataset_id: str):
        self.session = session
        self.dataset, self.version = datasets.require(session, dataset_id)
        if datasets._status(self.dataset, self.version) == "files_removed":
            raise AppError(409, "files_removed", "This dataset's local files were deleted, so it cannot be analyzed.")
        self.folder = Path(self.version.storage_path)
        self.summary = self.version.summary_json or {}
        self.config = self.version.config_json or {}
        s = models.Sample
        rows = session.execute(
            select(s.id, s.row_key, s.group_key, s.source_split, s.rel_path, s.meta_json)
            .where(s.version_id == self.version.id).order_by(s.index)
        ).all()
        self.samples = pd.DataFrame(rows, columns=["id", "row_key", "group_key", "source_split", "rel_path", "meta"])
        self.fields = list(
            session.scalars(select(models.LabelField).where(models.LabelField.version_id == self.version.id)
                            .order_by(models.LabelField.id))
        )

    @property
    def kind(self) -> str:
        if self.dataset.source == "fashionpedia":
            return "fashionpedia"
        return self.dataset.modality

    def __len__(self) -> int:
        return len(self.samples)

    def field(self, name: str | None) -> models.LabelField:
        if not self.fields:
            raise AppError(409, "no_labels", "This dataset has no labels.")
        if name is None:
            wanted = "attributes" if self.kind == "fashionpedia" and self.dataset.task_type == "multilabel" else None
            return next((f for f in self.fields if f.name == wanted), self.fields[0])
        found = next((f for f in self.fields if f.name == name), None)
        if found is None:
            raise AppError(422, "unknown_label_field", f"There is no label field called {name}.")
        return found

    def labels(self, field: models.LabelField) -> tuple[list[list[int]], list[str]]:
        """Class indices per sample, and the class names they index."""
        classes = self.session.execute(
            select(models.LabelClass.id, models.LabelClass.name)
            .where(models.LabelClass.field_id == field.id).order_by(models.LabelClass.id)
        ).all()
        index = {class_id: i for i, (class_id, _) in enumerate(classes)}
        position = {sample_id: i for i, sample_id in enumerate(self.samples["id"])}
        result: list[list[int]] = [[] for _ in range(len(self))]
        query = (
            select(models.SampleLabel.sample_id, models.SampleLabel.class_id)
            .join(models.LabelClass, models.LabelClass.id == models.SampleLabel.class_id)
            .where(models.LabelClass.field_id == field.id)
        )
        for sample_id, class_id in self.session.execute(query):
            result[position[sample_id]].append(index[class_id])
        return result, [name for _, name in classes]

    def table(self) -> pd.DataFrame:
        """The table rows behind the samples, in sample order."""
        path = self.folder / "data.parquet"
        if not path.is_file():
            raise AppError(409, "no_table", "This dataset has no table.")
        frame = pd.read_parquet(path)
        return frame.iloc[self.samples["row_key"].astype(int).to_numpy()].reset_index(drop=True)

    def text(self) -> pd.Series:
        frame = self.table()
        columns = [c for c in self.config.get("text_columns") or [] if c in frame.columns]
        if not columns:
            raise AppError(409, "no_text", "This dataset has no text column.")
        return frame[columns].fillna("").astype(str).agg(" ".join, axis=1)

    def variables(self) -> dict[str, tuple[str, pd.Series]]:
        """Everything that can be summarized: name -> (numeric or categorical, values in sample order)."""
        result: dict[str, tuple[str, pd.Series]] = {}

        def add(name, values, numeric):
            result[name] = ("numeric" if numeric else "categorical", pd.Series(values).reset_index(drop=True))

        if self.kind in ("tabular", "text"):
            frame = self.table()
            texts = set(self.config.get("text_columns") or [])
            types = {c["name"]: c["type"] for c in self.summary.get("columns") or [] if isinstance(c, dict)}
            for name in frame.columns:
                series = frame[name]
                if name in texts or types.get(name) == "text":
                    present = series.dropna().astype(str)
                    add(f"{name}: characters", series.map(lambda v: len(str(v)) if v is not None else np.nan), True)
                    add(f"{name}: words", series.map(lambda v: len(str(v).split()) if v is not None else np.nan), True)
                    if present.nunique() <= 50:
                        add(name, series, False)
                elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                    add(name, series.astype("float64"), True)
                else:
                    add(name, series.map(lambda v: ", ".join(map(str, v)) if isinstance(v, (list, np.ndarray)) else v), False)
            return result

        names = self.labels(self.fields[0]) if self.fields else ([], [])
        if self.fields:
            add(self.fields[0].name, [names[1][row[0]] if row else None for row in names[0]], False)
        if self.kind == "fashionpedia":
            rows = self.session.execute(
                select(models.FashionpediaInstance.sample_id, models.FashionpediaInstance.bbox_json,
                       models.FashionpediaInstance.attribute_ids_json)
                .join(models.Sample, models.Sample.id == models.FashionpediaInstance.sample_id)
                .where(models.Sample.version_id == self.version.id).order_by(models.Sample.index)
            ).all()
            widths = np.array([r.bbox_json[2] for r in rows])
            heights = np.array([r.bbox_json[3] for r in rows])
            add("box width (px)", widths, True)
            add("box height (px)", heights, True)
            add("box area (px²)", widths * heights, True)
            add("box aspect ratio (w/h)", widths / heights, True)
            add("attributes per instance", [len(r.attribute_ids_json) for r in rows], True)
        else:
            meta = [m or {} for m in self.samples["meta"]]
            widths = np.array([m.get("width", np.nan) for m in meta], dtype=float)
            heights = np.array([m.get("height", np.nan) for m in meta], dtype=float)
            add("image width (px)", widths, True)
            add("image height (px)", heights, True)
            add("aspect ratio (w/h)", widths / heights, True)
            add("file size (bytes)", [m.get("size", np.nan) for m in meta], True)
        add("official split" if self.kind == "fashionpedia" else "folder split", self.samples["source_split"], False)
        return result
