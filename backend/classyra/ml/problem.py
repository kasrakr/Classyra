"""Turns a saved split, preprocessing steps and a model choice into training matrices and an estimator."""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.utils.validation import has_fit_parameter

from classyra.errors import AppError
from classyra.ml import features, registry
from classyra.prep import catalog, image, tabular, text
from classyra.services import preprocessing, splits

SVM_ROW_LIMIT = 20_000
MATRIX_LIMIT = 3 * 1024**3  # bytes of a dense float matrix
STAT_IMAGES = 2000


def refuse(detail: str) -> AppError:
    return AppError(422, "incompatible", detail)


def densify(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


class Problem:
    """Everything fixed by the dataset, split and configuration; no model has been fitted."""

    def __init__(self, data, split_id: str, config: dict, statistics: dict | None = None):
        """`statistics` is the pixel normalization of an already trained model, so it is not learned again."""
        self.data, self.config, self.statistics = data, config, statistics
        self.split = splits.require(data, split_id)
        self.modality = preprocessing.modality_of(data)
        self.steps = catalog.resolve(self.modality, config.get("steps") or [])
        self.model = self._model(config["model_key"])
        self.params = registry.resolve_params(self.model, config.get("params") or {})
        self.seed = int(config.get("seed", 42))
        self.imbalance = config.get("imbalance") or "none"

        field = data.field(self.split.summary_json["field"])
        self.field = field.name
        labels, self.classes = data.labels(field)
        self.multilabel = field.kind == "multi"
        self.task = "multilabel" if self.multilabel else "binary" if len(self.classes) == 2 else "multiclass"
        if len(self.classes) < 2 and not self.multilabel:
            raise refuse("The target has only one class, so there is nothing to classify.")
        if self.multilabel:
            self.y = np.zeros((len(data), len(self.classes)), dtype=np.int8)
            for i, row in enumerate(labels):
                self.y[i, row] = 1
        else:
            if any(len(row) != 1 for row in labels):
                raise refuse("Some rows do not have exactly one label.")
            self.y = np.array([row[0] for row in labels])
        self.positive = None
        if self.task == "binary":
            wanted = config.get("positive_class")
            if wanted is not None and wanted not in self.classes:
                raise refuse(f"“{wanted}” is not one of the classes.")
            self.positive = self.classes.index(wanted) if wanted is not None else 1

        self.warnings: list[str] = []
        self.rows = {part: splits.positions(data, split_id, part) for part in splits.PARTS}
        self.folds = self._folds(split_id)
        if data.kind == "fashionpedia" and self.multilabel:
            self._drop_unlabeled()
        limit = int(config.get("row_limit") or 0)
        self.limited_from = None
        if limit and len(self.rows["train"]) > limit:
            self.limited_from = len(self.rows["train"])
            rng = np.random.default_rng(self.seed)
            self.rows["train"] = np.sort(rng.choice(self.rows["train"], limit, replace=False))
        self._check()
        self._cache: dict[tuple, np.ndarray] = {}
        if self.modality == "tabular":
            self._tabular_setup()
        elif self.modality == "text":
            self.documents = data.text()
        else:
            self._image_setup()

    def _model(self, key: str):
        return registry.require(key)

    def _drop_unlabeled(self) -> None:
        """A Fashionpedia instance with no attribute was not necessarily checked for any, so it is not a negative."""
        labeled = self.y.any(axis=1)
        dropped = sum(int((~labeled[r]).sum()) for r in self.rows.values())
        if dropped:
            self.rows = {part: r[labeled[r]] for part, r in self.rows.items()}
            self.folds = [f[labeled[f]] for f in self.folds]
            self.warnings.append(f"{dropped:,} instances without any attribute are left out of all parts.")
        if not len(self.rows["train"]):
            raise refuse("No training instance has an attribute.")

    # ---- checks that need no features ----

    def _check(self) -> None:
        m = self.model
        if self.modality not in m.modalities or self.task not in m.tasks:
            raise refuse(f"{m.name} does not support {self.task} {self.modality} data.")
        if self.imbalance not in ("none", "class_weight", "oversample", "undersample"):
            raise refuse("Unknown imbalance option.")
        if self.imbalance == "class_weight":
            if m.weighting is None:
                raise refuse(f"{m.name} cannot weight classes. Use oversampling, undersampling or another model.")
            if self.multilabel and m.weighting != "class_weight":
                raise refuse(f"{m.name} can only weight whole rows, which cannot balance several labels at once. "
                             "Choose no weighting or a model with per-class weights.")
        if self.imbalance in ("oversample", "undersample") and self.multilabel:
            raise refuse("Random over- and undersampling are defined for single-label tasks only.")
        if not self.multilabel:
            present = np.unique(self.y[self.rows["train"]])
            if len(present) < 2:
                raise refuse("The training rows contain only one class.")
            if len(present) < len(self.classes):
                self.warnings.append(f"{len(self.classes) - len(present)} class(es) have no training row, "
                                     "so the model can never predict them.")
        if m.key == "svm" and len(self.rows["train"]) > SVM_ROW_LIMIT:
            raise refuse(f"A support vector machine is limited to {SVM_ROW_LIMIT:,} training rows here; this split has "
                         f"{len(self.rows['train']):,}. Set a training row limit or pick a linear model.")
        if m.key == "lightgbm" and len(self.rows["train"]) < 2 * self.params["min_child_samples"]:
            raise refuse(f"With at least {self.params['min_child_samples']} rows per leaf, LightGBM cannot split "
                         f"{len(self.rows['train']):,} training rows and would predict one class. "
                         f"Lower it to {max(1, len(self.rows['train']) // 2)} or less.")
        if m.key == "knn" and self.params["n_neighbors"] > len(self.rows["train"]):
            raise refuse("There are fewer training rows than neighbours.")

    def _folds(self, split_id: str) -> list[np.ndarray]:
        from sqlalchemy import select

        from classyra.db import models

        a = models.SplitAssignment
        found = self.data.session.execute(
            select(a.sample_id, a.fold).where(a.split_set_id == split_id, a.fold.is_not(None))
        ).all()
        position = {sample_id: i for i, sample_id in enumerate(self.data.samples["id"])}
        groups: dict[int, list[int]] = {}
        for sample_id, fold in found:
            groups.setdefault(fold, []).append(position[sample_id])
        return [np.sort(np.array(groups[f])) for f in sorted(groups)]

    # ---- tabular ----

    def _tabular_setup(self) -> None:
        s = catalog.by_id(self.steps)
        frame = self.data.table()
        targets = set(self.data.config.get("target_columns") or ["label"])
        types = {c["name"]: c["type"] for c in self.data.summary.get("columns") or [] if isinstance(c, dict)}
        group = self.split.config_json.get("group_column")
        exclude = set(s["columns"]["params"]["exclude"]) | targets | {n for n, t in types.items() if t in ("text", "empty")}
        if group:
            exclude.add(group)
        self.numeric, self.categorical = tabular.split_columns(frame, exclude)
        if not self.numeric and not self.categorical:
            raise refuse("No feature columns are left.")
        self.frame = tabular.prepare(frame, self.numeric, self.categorical)
        keep = tabular.drop_rows_mask(self.frame, self.steps, self.numeric, self.categorical)
        self.rows = {part: r[keep[r]] for part, r in self.rows.items()}
        self.folds = [f[keep[f]] for f in self.folds]
        if not len(self.rows["train"]):
            raise refuse("Dropping rows with missing values leaves no training rows.")
        if s["select"]["enabled"] and self.multilabel:
            raise refuse("Feature selection scores one label per row, so it is not available for multilabel tasks.")

    # ---- image ----

    def _image_setup(self) -> None:
        s = catalog.by_id(self.steps)
        self.representation = self.config.get("representation") or "hog_color"
        if self.representation not in features.REPRESENTATIONS:
            raise refuse("Unknown image representation.")
        self.scaling = self.config.get("feature_scaling") or "standard"
        if self.scaling not in ("standard", "minmax", "none"):
            raise refuse("Unknown feature scaling.")
        self.augment = s["augment"]["enabled"]
        copies = 2 if self.augment else 1
        size = len(self.data) * copies * features.width(self.representation) * 8
        if size > MATRIX_LIMIT:
            raise refuse(f"The image features would need about {size / 1024**3:.1f} GB. "
                         "Set a training row limit or choose a smaller representation.")
        self.load = preprocessing._Images(self.data, s["input"]["params"])
        self.normalization = {"method": "scale", "mean": [0, 0, 0], "std": [1, 1, 1]}
        if self.statistics:
            self.normalization = self.statistics
        elif self.representation == "pixels":
            def statistics():
                chosen = self.rows["train"]
                if len(chosen) > STAT_IMAGES:
                    chosen = np.sort(np.random.default_rng(self.seed).choice(chosen, STAT_IMAGES, replace=False))
                return image.channel_statistics(image.geometry(self.load(i), self.steps) for i in chosen)

            self.normalization = image.normalization(self.steps, statistics)
        elif s["normalize"]["params"]["method"] != "scale":
            self.warnings.append("Pixel normalization applies to the raw-pixel representation only; it is not used here.")

    def image_features(self, positions: np.ndarray, augmented: bool = False, on_progress=None) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 1)
        result = []
        for n, i in enumerate(positions):
            key = (int(i), augmented)
            if key not in self._cache:
                picture = image.geometry(self.load(int(i)), self.steps)
                if augmented:
                    picture = image.augment(picture, self.steps, rng)
                self._cache[key] = features.extract(picture, self.representation, self.normalization)
            result.append(self._cache[key])
            if on_progress and (n % 25 == 0 or n == len(positions) - 1):
                on_progress(n + 1, len(positions))
        return np.stack(result) if result else np.empty((0, features.width(self.representation)))

    # ---- shared ----

    def inputs(self, positions: np.ndarray, on_progress=None):
        """What the saved pipeline expects for these samples."""
        if self.modality == "tabular":
            return self.frame.iloc[positions]
        if self.modality == "text":
            return self.documents.iloc[positions]
        return self.image_features(positions, on_progress=on_progress)

    def training_set(self, positions: np.ndarray, on_progress=None, log=None):
        """Inputs and targets for a fit. Row removal, augmentation and resampling happen only here."""
        positions = self.training_positions(positions, log)
        X = self.inputs(positions, on_progress)
        y = self.y[positions]
        if self.modality == "image" and self.augment:
            X = np.vstack([X, self.image_features(positions, augmented=True, on_progress=on_progress)])
            y = np.concatenate([y, y])
            if log:
                log("Added one randomly augmented copy of each training image.")
        return X, y

    def training_positions(self, positions: np.ndarray, log=None) -> np.ndarray:
        """Which rows a fit sees, after outlier removal and resampling."""
        positions = np.asarray(positions)
        if self.modality == "tabular":
            s = catalog.by_id(self.steps)
            out = s["outliers"]
            if out["enabled"] and out["params"]["action"] == "remove" and self.numeric:
                values = self.frame.iloc[positions][self.numeric]
                imputed = values.fillna(values.median())
                finder = tabular.OutlierClipper(out["params"]["method"], out["params"]["threshold"]).fit(imputed)
                mask = ~finder.outside(imputed).any(axis=1)
                if log:
                    log(f"Removed {int((~mask).sum()):,} outlier rows from training.")
                positions = positions[mask]
                if not len(positions):
                    raise refuse("Removing outliers leaves no training rows.")
        if self.imbalance in ("oversample", "undersample"):
            chosen = tabular.resample(self.y[positions], self.imbalance, self.seed)
            if log:
                log(f"{self.imbalance.capitalize()}: {len(positions):,} training rows become {len(chosen):,}.")
            positions = positions[chosen]
        return positions

    def estimator(self, params: dict) -> Pipeline:
        """An unfitted pipeline: preprocessing followed by the classifier."""
        m = self.model
        steps = []
        if self.modality == "tabular":
            steps += tabular.build(self.steps, self.numeric, self.categorical).steps
        elif self.modality == "text":
            steps.append(("vectorize", text.build(self.steps)))
        elif self.scaling != "none":
            steps.append(("scale", StandardScaler() if self.scaling == "standard" else MinMaxScaler()))
        if m.needs_dense:
            steps.append(("dense", FunctionTransformer(densify, accept_sparse=True)))

        classifier = m.factory(params, self.seed)
        if self.imbalance == "class_weight" and m.weighting == "class_weight":
            target = classifier.estimator if hasattr(classifier, "estimator") else classifier
            target.set_params(class_weight="balanced")
        if self.multilabel and m.multilabel == "one_vs_rest":
            from sklearn.multiclass import OneVsRestClassifier

            classifier = OneVsRestClassifier(classifier)
        steps.append(("model", classifier))
        return Pipeline(steps)

    def fit(self, params: dict, positions: np.ndarray, on_progress=None, log=None) -> Pipeline:
        X, y = self.training_set(positions, on_progress, log)
        pipeline = self.estimator(params)
        if "select" in pipeline.named_steps:
            # More features asked for than exist would raise, so keep them all instead.
            width = pipeline[:-1].named_steps["columns"].fit_transform(X, y).shape[1]
            if pipeline.named_steps["select"].k > width:
                pipeline.named_steps["select"].set_params(k="all")
        if self.model.needs_non_negative:
            head = pipeline[:-1]
            if head.steps:
                matrix = head.fit_transform(X, y)
            else:
                matrix = X
            lowest = matrix.min()
            if lowest < 0:
                raise refuse(f"{self.model.name} needs non-negative features, but the preprocessing produces negative "
                             "values. Use min-max scaling or turn scaling off (image pixels: scale 0 to 1).")
        options = {}
        if self.imbalance == "class_weight" and self.model.weighting == "sample_weight":
            if not has_fit_parameter(pipeline.named_steps["model"], "sample_weight"):
                raise refuse(f"The installed scikit-learn cannot weight rows for {self.model.name}.")
            from sklearn.utils.class_weight import compute_sample_weight

            options["model__sample_weight"] = compute_sample_weight("balanced", y)
        pipeline.fit(X, y, **options)
        return pipeline

    def describe(self) -> dict:
        result = {
            "modality": self.modality, "task": self.task, "target": self.field, "classes": len(self.classes),
            "parts": {p: int(len(r)) for p, r in self.rows.items()}, "folds": len(self.folds),
        }
        if self.modality == "tabular":
            result["columns"] = {"numeric": self.numeric, "categorical": self.categorical}
        if self.modality == "image":
            result["representation"] = features.REPRESENTATIONS[self.representation]
            result["features"] = features.width(self.representation)
        return result


def predict(pipeline: Pipeline, X, classes: int, multilabel: bool):
    """(predictions, scores per class or None, whether the scores are probabilities)."""
    predicted = pipeline.predict(X)
    model = pipeline.named_steps["model"]
    scores, probabilities = None, False
    if hasattr(model, "predict_proba"):
        try:
            scores, probabilities = pipeline.predict_proba(X), True
        except AttributeError:  # e.g. SGD with hinge loss
            scores = None
    if scores is None and hasattr(model, "decision_function"):
        scores = pipeline.decision_function(X)
    if multilabel:
        predicted = np.asarray(densify(predicted)).reshape(len(predicted), classes)
        if isinstance(scores, list):  # native multi-output trees give one array per label
            columns = []
            for i, block in enumerate(scores):
                known = list(model.classes_[i])
                columns.append(block[:, known.index(1)] if 1 in known else np.zeros(len(block)))
            scores = np.column_stack(columns)
        if scores is not None:
            scores = np.asarray(scores).reshape(len(predicted), classes)
        return predicted, scores, probabilities
    predicted = np.asarray(predicted).astype(int)
    if scores is not None:
        known = np.asarray(model.classes_).astype(int)
        scores = np.asarray(scores)
        if scores.ndim == 1:  # binary decision function
            scores = np.column_stack([-scores, scores])
        full = np.full((len(predicted), classes), 0.0 if probabilities else scores.min() - 1)
        full[:, known] = scores
        scores = full
    return predicted, scores, probabilities
