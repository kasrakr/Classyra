"""Tabular preprocessing as scikit-learn transformers, so a trained model can be saved with them."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from classyra.prep.catalog import by_id

MISSING_LABEL = "missing"


class OutlierClipper(TransformerMixin, BaseEstimator):
    """Limits learned in fit. With `clip` off it only records them."""

    def __init__(self, method="iqr", threshold=1.5, clip=True):
        self.method, self.threshold, self.clip = method, threshold, clip

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "iqr":
            q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
            spread = self.threshold * (q3 - q1)
            self.low_, self.high_ = q1 - spread, q3 + spread
        else:
            mean, spread = np.nanmean(X, axis=0), self.threshold * np.nanstd(X, axis=0)
            self.low_, self.high_ = mean - spread, mean + spread
        self.n_features_in_ = X.shape[1]
        return self

    def outside(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (X < self.low_) | (X > self.high_)

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.low_, self.high_) if self.clip else X

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Each category becomes its share of the training rows; unseen categories become 0."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.tables_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X[c].map(t).fillna(0).to_numpy(dtype=float) for c, t in zip(X.columns, self.tables_)])

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


def split_columns(frame: pd.DataFrame, exclude: set[str]) -> tuple[list[str], list[str]]:
    """(numeric, categorical) feature names."""
    names = [c for c in frame.columns if c not in exclude]
    numeric = [c for c in names if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]
    return numeric, [c for c in names if c not in numeric]


def prepare(frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Plain float and string columns with NaN for missing, the form the transformers expect."""
    result = {c: pd.to_numeric(frame[c]).astype("float64").replace([np.inf, -np.inf], np.nan) for c in numeric}
    for c in categorical:
        result[c] = frame[c].map(
            lambda v: np.nan if v is None or (np.isscalar(v) and pd.isna(v)) else
            ", ".join(map(str, v)) if isinstance(v, (list, np.ndarray)) else str(v)
        ).astype(object)
    return pd.DataFrame(result, index=frame.index)[numeric + categorical]


def drop_rows_mask(frame: pd.DataFrame, steps: list[dict], numeric: list[str], categorical: list[str]) -> np.ndarray:
    """Rows kept by a “drop rows” missing-value choice. It learns nothing, so it may run on every part."""
    params = by_id(steps)["missing"]["params"]
    keep = np.ones(len(frame), dtype=bool)
    if params["numeric"] == "drop_rows" and numeric:
        keep &= frame[numeric].notna().all(axis=1).to_numpy()
    if params["categorical"] == "drop_rows" and categorical:
        keep &= frame[categorical].notna().all(axis=1).to_numpy()
    return keep


def build(steps: list[dict], numeric: list[str], categorical: list[str]) -> Pipeline:
    """An unfitted pipeline. Row removal and resampling are not transforms; they act on training rows."""
    s = by_id(steps)
    missing, outliers, encode = s["missing"]["params"], s["outliers"], s["encode"]["params"]
    variance = s["variance"]["params"]["threshold"] if s["variance"]["enabled"] else None
    branches = []
    if numeric:
        how = missing["numeric"]
        steps_n = []
        if how == "knn":
            steps_n.append(("impute", KNNImputer(n_neighbors=5)))
        elif how != "drop_rows":
            strategy = {"mode": "most_frequent"}.get(how, how)
            steps_n.append(("impute", SimpleImputer(strategy=strategy, fill_value=missing["numeric_constant"]
                                                    if strategy == "constant" else None)))
        else:
            # Rows with gaps are already gone; this only guards prediction on new data.
            steps_n.append(("impute", SimpleImputer(strategy="median")))
        if outliers["enabled"]:
            p = outliers["params"]
            steps_n.append(("outliers", OutlierClipper(p["method"], p["threshold"], clip=p["action"] == "clip")))
        if variance is not None:
            steps_n.append(("variance", VarianceThreshold(variance)))
        if s["scale"]["enabled"]:
            scaler = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
            steps_n.append(("scale", scaler[s["scale"]["params"]["method"]]()))
        branches.append(("numeric", Pipeline(steps_n), numeric))
    if categorical:
        impute = (SimpleImputer(strategy="constant", fill_value=MISSING_LABEL) if missing["categorical"] == "constant"
                  else SimpleImputer(strategy="most_frequent"))
        encoder = {
            "onehot": OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=encode["max_categories"],
                                    sparse_output=False),
            "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            "frequency": FrequencyEncoder(),
        }[encode["method"]]
        steps_c = [("impute", impute), ("encode", encoder)]
        if variance is not None:
            steps_c.append(("variance", VarianceThreshold(variance)))
        branches.append(("categorical", Pipeline(steps_c), categorical))
    pipeline = [("columns", ColumnTransformer(branches, verbose_feature_names_out=False))]
    if s["select"]["enabled"]:
        p = s["select"]["params"]
        score = f_classif if p["score"] == "f_classif" else mutual_info_classif
        pipeline.append(("select", SelectKBest(score, k=p["k"])))
    return Pipeline(pipeline)


def resample(labels: np.ndarray, method: str, seed: int) -> np.ndarray:
    """Row numbers of the training data after random over- or undersampling."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    target = counts.max() if method == "oversample" else counts.min()
    chosen = []
    for c, n in zip(classes, counts):
        rows = np.flatnonzero(labels == c)
        if method == "oversample":
            chosen.append(np.concatenate([rows, rng.choice(rows, target - n, replace=True)]))
        else:
            chosen.append(rng.choice(rows, target, replace=False))
    return np.concatenate(chosen)


def class_weights(labels: np.ndarray) -> dict[str, float]:
    classes, counts = np.unique(labels, return_counts=True)
    return {str(c): float(len(labels) / (len(classes) * n)) for c, n in zip(classes, counts)}
