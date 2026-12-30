"""The classical models Classyra can train, described well enough to check compatibility and build forms.

To add a model, add one `Model` here. Routes and screens read this list; they do not name models.
"""

from collections.abc import Callable
from dataclasses import dataclass

from classyra.errors import AppError
from classyra.prep.catalog import flag, number, select

MODALITIES = ("tabular", "text", "image")
TASKS = ("binary", "multiclass", "multilabel")


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    factory: Callable  # (params, seed) -> unfitted estimator
    params: tuple = ()
    modalities: tuple = MODALITIES
    tasks: tuple = TASKS
    version: str = "1"
    representation: str = "Numeric feature matrix (dense or sparse)"
    multilabel: str = "one_vs_rest"  # or "native"
    weighting: str | None = "class_weight"  # "class_weight", "sample_weight" or None
    probabilities: str = "yes"  # "yes", "no" or "depends"
    needs_dense: bool = False
    needs_non_negative: bool = False
    constraints: tuple = ()


def _depth(value: int):
    return None if value == 0 else value


def _dummy(p, seed):
    from sklearn.dummy import DummyClassifier
    return DummyClassifier(strategy=p["strategy"], random_state=seed)


def _logistic(p, seed):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=p["C"], max_iter=p["max_iter"], random_state=seed)


def _tree(p, seed):
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(criterion=p["criterion"], max_depth=_depth(p["max_depth"]),
                                  min_samples_leaf=p["min_samples_leaf"], random_state=seed)


def _forest(kind):
    def build(p, seed):
        from sklearn import ensemble
        return getattr(ensemble, kind)(
            n_estimators=p["n_estimators"], max_depth=_depth(p["max_depth"]), min_samples_leaf=p["min_samples_leaf"],
            max_features=None if p["max_features"] == "all" else p["max_features"], random_state=seed, n_jobs=-1)
    return build


def _hist(p, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    # Early stopping would cut its own validation rows out of training, ignoring groups, so it is off.
    return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_iter=p["max_iter"],
                                          max_leaf_nodes=p["max_leaf_nodes"], l2_regularization=p["l2"],
                                          early_stopping=False, random_state=seed)


def _svm(p, seed):
    from sklearn.svm import SVC
    model = SVC(C=p["C"], kernel=p["kernel"], gamma="scale", random_state=seed)
    if p["probabilities"]:
        from sklearn.calibration import CalibratedClassifierCV
        return CalibratedClassifierCV(model, cv=3, ensemble=False)
    return model


def _knn(p, seed):
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier(n_neighbors=p["n_neighbors"], weights=p["weights"], metric=p["metric"])


def _gaussian(p, seed):
    from sklearn.naive_bayes import GaussianNB
    return GaussianNB(var_smoothing=p["var_smoothing"])


def _multinomial(p, seed):
    from sklearn.naive_bayes import MultinomialNB
    return MultinomialNB(alpha=p["alpha"])


def _bernoulli(p, seed):
    from sklearn.naive_bayes import BernoulliNB
    return BernoulliNB(alpha=p["alpha"], binarize=p["binarize"])


def _sgd(p, seed):
    from sklearn.linear_model import SGDClassifier
    return SGDClassifier(loss=p["loss"], alpha=p["alpha"], max_iter=p["max_iter"], random_state=seed)


def _mlp(p, seed):
    from sklearn.neural_network import MLPClassifier
    return MLPClassifier(hidden_layer_sizes=tuple(int(v) for v in p["hidden_layers"].split("-")), alpha=p["alpha"],
                         learning_rate_init=p["learning_rate"], max_iter=p["max_iter"], random_state=seed,
                         early_stopping=False)


def _xgboost(p, seed):
    from classyra.ml.boost import XGBoost
    return XGBoost(n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                   random_state=seed)


def _lightgbm(p, seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=p["n_estimators"], num_leaves=p["num_leaves"],
                          min_child_samples=p["min_child_samples"],
                          learning_rate=p["learning_rate"], random_state=seed, verbose=-1)


_FOREST = (
    number("n_estimators", "Trees", 200, 10, 2000, True),
    number("max_depth", "Maximum depth (0 = no limit)", 0, 0, 200, True),
    number("min_samples_leaf", "Minimum rows per leaf", 1, 1, 10000, True),
    select("max_features", "Features tried per split", "sqrt", [("sqrt", "Square root"), ("log2", "log2"), ("all", "All")]),
)
_ALPHA = number("alpha", "Smoothing α", 1.0, 0.000001, 100)

MODELS = {m.key: m for m in (
    Model("logistic_regression", "Logistic regression", _logistic,
          (number("C", "Inverse regularization C", 1.0, 0.0001, 10000),
           number("max_iter", "Maximum iterations", 1000, 50, 100000, True))),
    Model("decision_tree", "Decision tree", _tree,
          (select("criterion", "Split quality", "gini", [("gini", "Gini"), ("entropy", "Entropy")]),
           number("max_depth", "Maximum depth (0 = no limit)", 0, 0, 200, True),
           number("min_samples_leaf", "Minimum rows per leaf", 1, 1, 10000, True)), multilabel="native"),
    Model("random_forest", "Random forest", _forest("RandomForestClassifier"), _FOREST, multilabel="native"),
    Model("extra_trees", "Extra trees", _forest("ExtraTreesClassifier"), _FOREST, multilabel="native"),
    Model("hist_gradient_boosting", "Histogram gradient boosting", _hist,
          (number("learning_rate", "Learning rate", 0.1, 0.001, 1),
           number("max_iter", "Boosting rounds", 100, 10, 2000, True),
           number("max_leaf_nodes", "Leaves per tree", 31, 2, 512, True),
           number("l2", "L2 regularization", 0, 0, 100)), needs_dense=True, representation="Dense numeric matrix",
          constraints=("Sparse text features are expanded to a dense matrix, which needs much memory.",)),
    Model("svm", "Support vector machine", _svm,
          (number("C", "Regularization C", 1.0, 0.0001, 10000),
           select("kernel", "Kernel", "rbf", [("rbf", "RBF"), ("linear", "Linear"), ("poly", "Polynomial")]),
           flag("probabilities", "Calibrate probabilities (3-fold inside training, slower)")),
          probabilities="depends",
          constraints=("Fit time grows roughly with the square of the row count; limited to 20,000 training rows.",
                       "Gives probabilities only when calibration is on.")),
    Model("knn", "K-nearest neighbours", _knn,
          (number("n_neighbors", "Neighbours", 5, 1, 500, True),
           select("weights", "Vote", "uniform", [("uniform", "Equal"), ("distance", "Closer counts more")]),
           select("metric", "Distance", "euclidean", [("euclidean", "Euclidean"), ("manhattan", "Manhattan"), ("cosine", "Cosine")])),
          multilabel="native", weighting=None,
          constraints=("Stores the training rows inside the model file.", "No class weights.")),
    Model("gaussian_nb", "Gaussian naive Bayes", _gaussian,
          (number("var_smoothing", "Variance smoothing", 1e-9, 1e-12, 1),), weighting="sample_weight",
          needs_dense=True, representation="Dense numeric matrix"),
    Model("multinomial_nb", "Multinomial naive Bayes", _multinomial, (_ALPHA,), weighting="sample_weight",
          needs_non_negative=True, representation="Non-negative features such as counts or TF-IDF",
          constraints=("Features must not be negative: use min-max scaling or none, not standard scaling.",)),
    Model("bernoulli_nb", "Bernoulli naive Bayes", _bernoulli,
          (_ALPHA, number("binarize", "Present when above", 0.0, -1e9, 1e9)), weighting="sample_weight",
          representation="Features read as present or absent"),
    Model("sgd", "SGD linear classifier", _sgd,
          (select("loss", "Loss", "log_loss", [("log_loss", "Logistic"), ("hinge", "Hinge (linear SVM)"), ("modified_huber", "Modified Huber")]),
           number("alpha", "Regularization α", 0.0001, 0.0000001, 10),
           number("max_iter", "Maximum epochs", 1000, 5, 100000, True)),
          probabilities="depends", constraints=("Hinge loss gives no probabilities.",)),
    Model("mlp", "Multi-layer perceptron", _mlp,
          (select("hidden_layers", "Hidden layers", "100", [("50", "50"), ("100", "100"), ("128-64", "128, 64"), ("256-128", "256, 128")]),
           number("alpha", "L2 penalty α", 0.0001, 0, 10),
           number("learning_rate", "Learning rate", 0.001, 0.00001, 1),
           number("max_iter", "Maximum epochs", 200, 5, 5000, True)), multilabel="native", weighting="sample_weight",
          constraints=("Scale the features first; unscaled inputs converge badly.",)),
    Model("xgboost", "XGBoost", _xgboost,
          (number("n_estimators", "Boosting rounds", 200, 10, 5000, True), number("max_depth", "Maximum depth", 6, 1, 30, True),
           number("learning_rate", "Learning rate", 0.1, 0.001, 1)), weighting="sample_weight"),
    Model("lightgbm", "LightGBM", _lightgbm,
          (number("n_estimators", "Boosting rounds", 200, 10, 5000, True), number("num_leaves", "Leaves per tree", 31, 2, 1024, True),
           number("min_child_samples", "Minimum rows per leaf", 20, 1, 10000, True),
           number("learning_rate", "Learning rate", 0.1, 0.001, 1))),
    # Listed last so that it is never the model a form starts with.
    Model("dummy", "Dummy baseline", _dummy,
          (select("strategy", "Guess", "prior", [("prior", "The most common class"),
                                                  ("stratified", "At random, in the training proportions")]),),
          multilabel="native", weighting=None, representation="Ignores the features",
          constraints=("Learns only how common each class is. A model that does not beat it has learnt nothing useful.",)),
)}


def require(key: str) -> Model:
    model = MODELS.get(key)
    if model is None:
        raise AppError(422, "unknown_model", f"There is no model called {key}.")
    return model


def resolve_params(model: Model, given: dict) -> dict:
    """Every parameter with a validated value."""
    extra = set(given) - {p["name"] for p in model.params}
    if extra:
        raise AppError(422, "unknown_parameter", f"{model.name} has no parameter {', '.join(sorted(extra))}.")
    result = {}
    for p in model.params:
        value = given.get(p["name"], p["default"])
        if p["type"] == "select":
            ok = value in [o["value"] for o in p["options"]]
        elif p["type"] == "boolean":
            ok = isinstance(value, bool)
        else:
            ok = (isinstance(value, (int, float)) and not isinstance(value, bool) and p["min"] <= value <= p["max"]
                  and (not p["integer"] or value == int(value)))
            if ok:
                value = int(value) if p["integer"] else float(value)
        if not ok:
            raise AppError(422, "bad_parameter", f"{model.name}: “{p['label']}” has a value that is not allowed.")
        result[p["name"]] = value
    return result


def catalog() -> list[dict]:
    fields = ("key", "name", "version", "modalities", "tasks", "representation", "multilabel", "weighting",
              "probabilities", "constraints", "params")
    return [{f: getattr(m, f) for f in fields} for m in MODELS.values()]
