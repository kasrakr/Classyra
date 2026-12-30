"""XGBoost behind the label handling every other classifier here already has."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class XGBoost(ClassifierMixin, BaseEstimator):
    """XGBClassifier insists on labels 0..n-1 with none missing. A rare class can be absent from a fold or a
    row-limited training part, so labels are renumbered for the fit and mapped back afterwards."""

    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.1, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        from xgboost import XGBClassifier

        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.model_ = XGBClassifier(tree_method="hist", **self.get_params())
        self.model_.fit(X, encoded, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.classes_[np.asarray(self.model_.predict(X)).astype(int)]

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
