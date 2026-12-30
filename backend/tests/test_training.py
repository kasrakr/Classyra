"""Training end to end: compatibility, the three task types, saved models, cancellation and tracking."""

import json

import joblib
import numpy as np
import pytest

from classyra.ml import registry

from .conftest import HEADERS, wait_for
from .fixtures import fashionpedia_inbox, image_bytes, inspect, register, upload, zip_bytes


def make(client, modality, files, name, **config):
    import_id = upload(client, modality, files)
    inspect(client, import_id)
    return register(client, import_id, name, **config)


def table(client, classes=2, rows=150, name="t"):
    rng = np.random.default_rng(0)
    lines = ["a,b,color,label"]
    for i in range(rows):
        # Class 0 is the common one, so that imbalance options have something to do.
        label = 0 if i % 3 else (i // 3) % classes
        lines.append(f"{label * 3 + rng.normal():.3f},{rng.normal():.3f},{'red' if i % 2 else 'blue'},c{label}")
    task = "binary" if classes == 2 else "multiclass"
    return make(client, "tabular", {f"{name}.csv": "\n".join(lines).encode()}, name, task_type=task,
                target_columns=["label"])


def split(client, dataset, **body):
    body = {"name": "s", "strategy": "stratified", "ratios": [0.6, 0.2, 0.2], **body}
    response = client.post(f"/api/v1/datasets/{dataset['id']}/splits", json=body, headers=HEADERS)
    assert response.status_code == 201, response.text
    return response.json()


def request(dataset, made, model, **extra):
    return {"dataset_id": dataset["id"], "split_id": made["id"], "model_key": model, **extra}


def check(client, body):
    response = client.post("/api/v1/runs/check", json=body, headers=HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


def start(client, body):
    response = client.post("/api/v1/runs", json=body, headers=HEADERS)
    assert response.status_code == 202, response.text
    return response.json()


def finish(client, started, state="succeeded"):
    task = wait_for(client, started["task_id"], "succeeded", "failed", "cancelled", timeout=120)
    run = client.get(f"/api/v1/runs/{started['run_id']}").json()
    assert task["state"] == state and run["state"] == state, (task, run["error"], run["logs"])
    return run


def value(report, name):
    return next(m["value"] for m in report["metrics"] if m["name"] == name)


def evaluate(client, run_id):
    response = client.post(f"/api/v1/runs/{run_id}/evaluate", json={}, headers=HEADERS)
    assert response.status_code == 202, response.text
    task = wait_for(client, response.json()["task_id"], "succeeded", "failed", timeout=120)
    assert task["state"] == "succeeded", task
    return client.get(f"/api/v1/runs/{run_id}").json()


def test_every_model_builds_with_its_defaults():
    for model in registry.MODELS.values():
        assert model.factory(registry.resolve_params(model, {}), 0) is not None
    listed = {m["key"]: m for m in registry.catalog()}
    assert {"xgboost", "lightgbm"} <= set(listed) and listed["random_forest"]["multilabel"] == "native"


@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_boosting_libraries_train_save_and_evaluate(client, model):
    dataset = table(client, classes=3, rows=240)
    made = split(client, dataset)
    body = request(dataset, made, model, imbalance="class_weight", params={"n_estimators": 20})
    run = finish(client, start(client, body))
    assert value(run["metrics"]["val"], "balanced_accuracy") > 0.6
    assert value(run["metrics"]["val"], "log_loss") is not None
    assert run["environment"][model]
    assert evaluate(client, run["id"])["test_evaluation_count"] == 1


@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_boosting_libraries_cope_with_a_class_missing_from_training(model):
    X = np.random.default_rng(0).normal(size=(90, 3))
    y = np.where(X[:, 0] > 0, 2, 0)  # class 1 never appears
    fitted = registry.MODELS[model].factory(registry.resolve_params(registry.MODELS[model], {}), 0).fit(X, y)
    assert set(fitted.predict(X)) <= {0, 2} and fitted.classes_.tolist() == [0, 2]
    assert fitted.predict_proba(X).shape == (90, 2)


def test_compatibility_is_explained_before_a_run_exists(client):
    dataset = table(client)
    made = split(client, dataset)
    refused = check(client, request(dataset, made, "multinomial_nb"))
    assert not refused["ok"] and "non-negative" in refused["problems"][0]
    assert check(client, request(dataset, made, "multinomial_nb",
                                 steps=[{"id": "scale", "params": {"method": "minmax"}}]))["ok"]
    assert "cannot weight" in check(client, request(dataset, made, "knn", imbalance="class_weight"))["problems"][0]
    assert "no cross-validation folds" in check(client, request(dataset, made, "knn", cross_validate=True))["problems"][0]
    assert "no parameter" in check(client, request(dataset, made, "knn", params={"C": 1}))["problems"][0]
    response = client.post("/api/v1/runs", json=request(dataset, made, "multinomial_nb"), headers=HEADERS)
    assert response.status_code == 422
    assert client.get("/api/v1/experiments").json() == []  # a refused request leaves nothing behind


def test_binary_run_is_tracked_saved_reloaded_and_evaluated(client, settings):
    dataset = table(client)
    made = split(client, dataset)
    started = start(client, request(dataset, made, "logistic_regression", imbalance="class_weight"))
    # Registered the moment it starts, not when it ends.
    assert client.get("/api/v1/experiments").json()[0]["runs"] == 1
    run = finish(client, started)
    assert value(run["metrics"]["val"], "balanced_accuracy") > 0.8
    assert 0 <= value(run["metrics"]["val"], "roc_auc") <= 1 and value(run["metrics"]["val"], "log_loss") is not None
    assert run["test"] is None and run["test_evaluation_count"] == 0  # training never looks at test rows
    assert run["environment"]["scikit_learn"] and any("predictions match" in l["message"] for l in run["logs"])

    path = settings.artifact_root / "runs" / run["id"] / "model.joblib"
    bundle = joblib.load(path)
    # Preprocessing travels with the model: raw rows go straight in.
    import pandas as pd

    raw = pd.DataFrame({"a": [0.0, 3.0], "b": [0.0, 0.0], "color": ["red", "unseen"]})
    assert bundle["pipeline"].predict(raw).tolist() == [0, 1]

    evaluated = evaluate(client, run["id"])
    assert evaluated["test"]["samples"] == made["summary"]["parts"]["test"]["samples"]
    assert evaluated["test_evaluation_count"] == 1
    assert client.get(f"/api/v1/runs/{run['id']}/model").status_code == 200

    path.write_bytes(path.read_bytes() + b"x")
    response = client.post(f"/api/v1/runs/{run['id']}/evaluate", json={}, headers=HEADERS)
    task = wait_for(client, response.json()["task_id"], "failed", "succeeded", timeout=60)
    assert task["state"] == "failed" and "not the one Classyra wrote" in task["error"]["detail"]

    # The split and dataset cannot disappear under a tracked run.
    assert client.delete(f"/api/v1/splits/{made['id']}", headers=HEADERS).status_code == 409
    assert client.delete(f"/api/v1/datasets/{dataset['id']}?confirm=t", headers=HEADERS).status_code == 409
    assert client.delete(f"/api/v1/experiments/{run['experiment_id']}", headers=HEADERS).status_code == 204
    assert not path.exists() and client.delete(f"/api/v1/splits/{made['id']}", headers=HEADERS).status_code == 204


def test_multiclass_search_and_cross_validation_are_recorded(client):
    dataset = table(client, classes=3, rows=180)
    made = split(client, dataset, folds=3)
    searched = finish(client, start(client, request(
        dataset, made, "decision_tree",
        search={"kind": "grid", "space": {"max_depth": [1, 4]}, "metric": "balanced_accuracy"})))
    search = searched["metrics"]["search"]
    assert [c["params"]["max_depth"] for c in search["candidates"]] == [1, 4]
    best = search["candidates"][search["selected"]]
    assert best["score"] == max(c["score"] for c in search["candidates"]) and "3-fold" in search["compared_on"]
    assert value(searched["metrics"]["val"], "roc_auc_ovr_macro") is not None
    assert len(searched["metrics"]["val"]["confusion"]) == 3

    crossed = finish(client, start(client, request(
        dataset, made, "svm", cross_validate=True, parent_run_id=searched["id"], imbalance="undersample")))
    assert len(crossed["metrics"]["cross_validation"]["summary"]["accuracy"]["folds"]) == 3
    # SVM without calibration gives scores but no probabilities.
    report = crossed["metrics"]["val"]
    assert value(report, "log_loss") is None and value(report, "roc_auc_ovr_macro") is not None
    assert crossed["number"] == 2 and crossed["parent_run_id"] == searched["id"]
    assert crossed["experiment_id"] == searched["experiment_id"]


def texts(client):
    words = {"a": "apple banana fruit", "b": "engine wheel road"}
    lines = []
    for i in range(80):
        tags = ["a"] if i % 3 == 0 else ["b"] if i % 3 == 1 else ["a", "b"]
        lines.append(json.dumps({"review": " ".join(words[t] for t in tags) + f" note{i}", "tags": tags}))
    return make(client, "text", {"r.jsonl": "\n".join(lines).encode()}, "text", task_type="multilabel",
                target_columns=["tags"], text_columns=["review"])


@pytest.mark.parametrize("model", ["logistic_regression", "random_forest", "multinomial_nb", "xgboost", "lightgbm"])
def test_multilabel_text_with_native_and_wrapped_estimators(client, model):
    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    extra = {}
    if model in ("xgboost", "lightgbm"):
        # Each document has a unique word, which shifts TF-IDF weights on unseen rows; counts do not shift.
        extra = {"steps": [{"id": "vectorize", "params": {"method": "counts"}}]}
    if model == "lightgbm":
        extra["params"] = {"min_child_samples": 5}
    run = finish(client, start(client, request(dataset, made, model, **extra)))
    report = run["metrics"]["val"]
    assert value(report, "f1_micro") > 0.9 and value(report, "mean_average_precision") > 0.9
    assert report["confusion"] is None and len(report["per_class"]) == 2
    assert evaluate(client, run["id"])["test"]["samples"]


@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_boosting_libraries_on_images(client, model):
    files = {}
    for label, color in (("red", (220, 10, 10)), ("blue", (10, 10, 220))):
        for i in range(30):
            files[f"{label}/{i}.png"] = image_bytes((color[0], i * 8, color[2]))
    dataset = make(client, "image", {"d.zip": zip_bytes(files)}, "colors")
    made = split(client, dataset)
    params = {"n_estimators": 20}
    if model == "lightgbm":
        assert "Lower it to" in check(client, request(dataset, made, model, representation="color"))["problems"][0]
        params["min_child_samples"] = 5
    run = finish(client, start(client, request(dataset, made, model, representation="color", params=params)))
    assert value(run["metrics"]["val"], "accuracy") > 0.9


def test_multilabel_refusals(client):
    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    assert "single-label" in check(client, request(dataset, made, "random_forest", imbalance="oversample"))["problems"][0]
    assert "whole rows" in check(client, request(dataset, made, "gaussian_nb", imbalance="class_weight"))["problems"][0]
    assert check(client, request(dataset, made, "logistic_regression", imbalance="class_weight"))["ok"]


def test_image_representations_and_augmentation(client):
    files = {}
    for label, color in (("red", (220, 10, 10)), ("blue", (10, 10, 220))):
        for i in range(12):
            files[f"{label}/{i}.png"] = image_bytes((color[0], i * 9, color[2]))
    dataset = make(client, "image", {"d.zip": zip_bytes(files)}, "colors")
    made = split(client, dataset)
    for extra in ({"representation": "color"},
                  {"representation": "pixels", "steps": [{"id": "resize", "params": {"size": 32}},
                                                         {"id": "normalize", "params": {"method": "train"}},
                                                         {"id": "augment", "enabled": True}]}):
        run = finish(client, start(client, request(dataset, made, "logistic_regression", **extra)))
        assert value(run["metrics"]["val"], "accuracy") == 1.0
        assert evaluate(client, run["id"])["test"]["samples"]
    assert run["summary"]["features"] == 3072
    assert any("augmented copy" in l["message"] for l in run["logs"])


def test_fashionpedia_category_and_attribute_runs(client, settings):
    fashionpedia_inbox(settings.fashionpedia_inbox)
    import_id = client.post("/api/v1/imports", json={"modality": "fashionpedia"}, headers=HEADERS).json()["id"]
    inspect(client, import_id)
    dataset = register(client, import_id, "fp", task_type="multiclass", include_parts=True, include_crowd=True)
    for name, model, task in (("category", "decision_tree", None), ("attributes", "extra_trees", "multilabel")):
        made = split(client, dataset, strategy="predefined", ratios=[0.6, 0.0, 0.4], field=name, name=name)
        run = finish(client, start(client, request(dataset, made, model)))
        assert run["summary"]["task"] == (task or run["summary"]["task"])
        assert "val" not in run["metrics"] and evaluate(client, run["id"])["test"]["samples"]


def test_cancelled_run_keeps_its_record_and_no_model(client, settings):
    dataset = table(client, rows=3000, name="big")
    made = split(client, dataset)
    started = start(client, request(dataset, made, "random_forest", params={"n_estimators": 2000}))
    wait_for(client, started["task_id"], "running", "succeeded")
    client.post(f"/api/v1/tasks/{started['task_id']}/cancel", headers=HEADERS)
    run = finish(client, started, "cancelled")
    assert run["artifact"] is None and not list((settings.artifact_root / "runs").glob("*/model.joblib"))
    assert client.get("/api/v1/experiments").json()[0]["runs"] == 1
    refused = client.post(f"/api/v1/runs/{run['id']}/evaluate", json={}, headers=HEADERS)
    assert refused.status_code == 409


def test_a_failure_inside_the_worker_is_reported_with_a_trace_id(client, settings):
    dataset = table(client)
    made = split(client, dataset)
    # Hold the only worker slot, then take the table away before training can read it.
    holder = client.post("/api/v1/tasks/test", json={"steps": 40, "delay_ms": 100}, headers=HEADERS).json()
    started = start(client, request(dataset, made, "decision_tree"))
    for path in settings.dataset_root.rglob("data.parquet"):
        path.unlink()
    wait_for(client, holder["task_id"], "succeeded")
    run = finish(client, started, "failed")
    assert run["error"]["trace_id"] and "no table" in run["error"]["detail"]
    assert any(run["error"]["trace_id"] in line["message"] for line in run["logs"])
    assert run["artifact"] is None
