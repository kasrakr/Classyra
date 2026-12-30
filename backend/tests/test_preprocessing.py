"""Leakage safety: learned values come from training rows only, and groups are never divided."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from classyra.prep import catalog, tabular, text
from classyra.prep.splits import assign
from classyra.services import preprocessing

from .conftest import HEADERS
from .fixtures import CSV, JSONL, fashionpedia_inbox, image_bytes, inspect, register, upload, zip_bytes


class FakeData:
    """Stands in for a dataset so that the rows of each part can be chosen exactly."""

    def __init__(self, frame, config=None, text_values=None):
        self.frame, self.config, self.summary, self.text_values = frame, config or {"target_columns": ["label"]}, {}, text_values

    def table(self):
        return self.frame

    def text(self):
        return pd.Series(self.text_values)


def poisoned_rows():
    """Training rows are small numbers and colors a/b; validation and test are wildly different."""
    train = {"x": [1.0, 2.0, 3.0, np.nan, 4.0, 5.0], "color": ["a", "b", "a", "a", "b", "a"]}
    other = {"x": [10_000.0, 20_000.0, np.nan, 30_000.0], "color": ["zz", "yy", "zz", "zz"]}
    frame = pd.concat([pd.DataFrame(train), pd.DataFrame(other)], ignore_index=True)
    frame["label"] = ["0", "1"] * 5
    rows = {"train": np.arange(6), "val": np.array([6, 7]), "test": np.array([8, 9])}
    labels = [[i % 2] for i in range(10)]
    return frame, rows, labels


def tabular_steps(**changes):
    chosen = [{"id": k, "enabled": True, "params": v} for k, v in changes.items()]
    return catalog.resolve("tabular", chosen)


def test_tabular_statistics_come_from_training_rows_only(monkeypatch):
    frame, rows, labels = poisoned_rows()
    captured = {}
    original = tabular.build

    def spy(*args):
        captured["pipeline"] = original(*args)
        return captured["pipeline"]

    monkeypatch.setattr(tabular, "build", spy)
    steps = tabular_steps(missing={"numeric": "mean"}, select={"k": 2})
    result = preprocessing._tabular(FakeData(frame), steps, rows, labels, ["0", "1"], False, 0, None)
    branches = captured["pipeline"].named_steps["columns"].named_transformers_
    assert branches["numeric"].named_steps["impute"].statistics_[0] == pytest.approx(3.0)
    assert branches["numeric"].named_steps["scale"].mean_[0] == pytest.approx(3.0)
    assert list(branches["categorical"].named_steps["encode"].categories_[0]) == ["a", "b"]
    assert "zz" not in json.dumps(result["before"]) + json.dumps(result["after"])

    # Changing validation and test values changes nothing that was learned.
    changed = frame.copy()
    changed.loc[6:, "x"] = -5.0
    again = preprocessing._tabular(FakeData(changed), steps, rows, labels, ["0", "1"], False, 0, None)
    assert again["after"] == result["after"] and again["notes"] == result["notes"]


def test_fitted_pipeline_can_be_saved_and_handles_unseen_categories(tmp_path):
    frame, rows, labels = poisoned_rows()
    features = tabular.prepare(frame, ["x"], ["color"])
    pipeline = tabular.build(tabular_steps(outliers={}, encode={"method": "frequency"}), ["x"], ["color"])
    pipeline.fit(features.iloc[rows["train"]], np.array([labels[i][0] for i in rows["train"]]))
    joblib.dump(pipeline, tmp_path / "p.joblib")
    out = joblib.load(tmp_path / "p.joblib").transform(features.iloc[rows["test"]])
    assert out.shape == (2, 2) and np.allclose(out[:, 1], 0)


def test_text_vocabulary_comes_from_training_rows_only(tmp_path):
    documents = ["Apple banana", "banana cherry", "apple apple"] + ["zebra quokka", "walrus"]
    rows = {"train": np.arange(3), "val": np.array([3]), "test": np.array([4])}
    steps = catalog.resolve("text", [{"id": "normalize", "params": {"lowercase": True}}])
    result = preprocessing._text(FakeData(None, text_values=documents), steps, rows,
                                 [[0]] * 5, ["x"], False, 0, 0)
    assert result["vocabulary"] == ["apple", "banana", "cherry"]
    assert "1 validation text(s) contain no known term" in result["summaries"]["vectorize"]
    assert result["examples"][0]["raw"] == "Apple banana" and result["examples"][0]["normalized"] == "apple banana"
    vectorizer = text.build(steps).fit(documents[:3])
    joblib.dump(vectorizer, tmp_path / "v.joblib")
    assert joblib.load(tmp_path / "v.joblib").transform(["APPLE"]).nnz == 1


def test_groups_are_never_divided():
    rng = np.random.default_rng(1)
    for trial in range(30):
        groups = rng.integers(0, 60, 300)
        labels = [[int(c)] for c in rng.integers(0, 4, 300)]
        for given in (None, labels):
            parts = assign(groups, given, [0.6, 0.2, 0.2], trial)
            assert pd.Series(parts).groupby(groups).nunique().max() == 1
            assert np.bincount(parts, minlength=3).min() > 30


def test_stratified_split_keeps_proportions_and_is_seeded():
    labels = [[0]] * 900 + [[1]] * 100
    groups = np.arange(1000)
    parts = assign(groups, labels, [0.7, 0.15, 0.15], 7)
    assert np.bincount(parts[900:]).tolist() == [70, 15, 15]
    assert np.array_equal(parts, assign(groups, labels, [0.7, 0.15, 0.15], 7))
    assert not np.array_equal(parts, assign(groups, labels, [0.7, 0.15, 0.15], 8))


def make(client, modality, files, name, **config):
    import_id = upload(client, modality, files)
    inspect(client, import_id)
    return register(client, import_id, name, **config)


def split(client, dataset_id, expect=201, **body):
    response = client.post(f"/api/v1/datasets/{dataset_id}/splits", json={"name": "s", **body}, headers=HEADERS)
    assert response.status_code == expect, response.text
    return response.json()


def preview(client, dataset_id, split_id, steps=(), expect=200):
    response = client.post(f"/api/v1/datasets/{dataset_id}/preprocessing/preview",
                           json={"split_id": split_id, "steps": list(steps)}, headers=HEADERS)
    assert response.status_code == expect, response.text
    return response.json()


def test_fashionpedia_instances_of_one_image_share_a_part(client, settings):
    fashionpedia_inbox(settings.fashionpedia_inbox)
    import_id = client.post("/api/v1/imports", json={"modality": "fashionpedia"}, headers=HEADERS).json()["id"]
    inspect(client, import_id)
    dataset = register(client, import_id, "fp", task_type="multiclass", include_parts=True, include_crowd=True)
    refused = split(client, dataset["id"], 422, strategy="random")
    assert "must stay together" in refused["detail"]
    made = split(client, dataset["id"], strategy="predefined", ratios=[0.6, 0.2, 0.2])
    assert made["summary"]["grouped_by"] == "source image" and made["summary"]["groups_divided"] == 0
    assert made["summary"]["parts"]["test"]["groups"] == 1  # the official validation image
    from sqlalchemy import select

    from classyra.db import models

    with client.app.state.sessions() as session:
        rows = session.execute(
            select(models.FashionpediaInstance.image_id, models.SplitAssignment.part,
                   models.FashionpediaInstance.source_split)
            .join(models.SplitAssignment, models.SplitAssignment.sample_id == models.FashionpediaInstance.sample_id)
        ).all()
    parts = {}
    for image_id, part, official in rows:
        parts.setdefault(image_id, set()).add(part)
        assert (part == "test") == (official == "val")
    assert all(len(p) == 1 for p in parts.values())
    result = preview(client, dataset["id"], made["id"], [{"id": "input", "params": {"region": "mask"}}])
    assert result["examples"][0]["after"].startswith("data:image/png")


def image_folders(colors):
    files = {}
    for part, (red, blue) in colors.items():
        for label in ("a", "b"):
            for i in range(3):
                files[f"{part}/{label}/{i}.png"] = image_bytes((red, i * 10 + (label == "b"), blue))
    return {"d.zip": zip_bytes(files)}


def test_image_normalization_uses_training_images_only(client):
    files = image_folders({"train": (200, 0), "val": (0, 200), "test": (0, 100)})
    dataset = make(client, "image", files, "predefined")
    made = split(client, dataset["id"], strategy="predefined")
    result = preview(client, dataset["id"], made["id"], [
        {"id": "normalize", "params": {"method": "train"}},
        {"id": "resize", "params": {"method": "stretch"}},  # no white padding in the statistics
        {"id": "augment", "enabled": True},
    ])
    assert result["normalization"]["mean"][0] == pytest.approx(200 / 255, abs=1e-3)
    assert result["normalization"]["mean"][2] == 0 and result["normalization"]["images"] == 6
    assert len(result["examples"][0]["augmented"]) == 3
    assert "hflip" not in " ".join(result["transforms"]["evaluation"])


def test_copies_across_predefined_folders_are_moved_to_one_part(client):
    files = image_folders({"train": (200, 0), "val": (0, 200), "test": (0, 200)})  # val and test are identical
    dataset = make(client, "image", files, "copies")
    made = split(client, dataset["id"], strategy="predefined")
    assert made["summary"]["parts"]["test"]["samples"] == 12 and made["summary"]["groups_divided"] == 0
    assert made["summary"]["parts"]["val"]["samples"] > 0  # carved from training instead
    assert any("no group spans two parts" in w for w in made["summary"]["warnings"])


def test_splits_and_configs_are_persisted_and_reusable(client):
    dataset = make(client, "tabular", {"t.csv": CSV.encode()}, "table", task_type="binary", target_columns=["label"])
    url = f"/api/v1/datasets/{dataset['id']}"
    grouped = split(client, dataset["id"], strategy="stratified_group", group_column="id", folds=3,
                    ratios=[0.6, 0.2, 0.2])
    assert sum(grouped["summary"]["folds"]) == grouped["summary"]["parts"]["train"]["samples"]
    assert sum(p["samples"] for p in grouped["summary"]["parts"].values()) == 30
    assert client.get(f"{url}/splits").json()[0]["fingerprint"] == grouped["fingerprint"]
    assert "group column" in split(client, dataset["id"], 422, strategy="group")["detail"]

    result = preview(client, dataset["id"], grouped["id"], [{"id": "imbalance", "enabled": True,
                                                             "params": {"method": "oversample"}}])
    assert result["fitted_on"]["part"] == "train" and len(set(result["classes"]["after"].values())) == 1
    assert result["features_out"] >= 3

    body = {"name": "mine", "modality": "tabular", "steps": [{"id": "scale", "params": {"method": "robust"}}]}
    saved = client.put("/api/v1/preprocessing/configs", json=body, headers=HEADERS).json()
    listed = client.get("/api/v1/preprocessing/configs").json()
    assert listed[0]["id"] == saved["id"] and len(listed[0]["steps"]) == len(catalog.STEPS["tabular"])
    assert preview(client, dataset["id"], grouped["id"], listed[0]["steps"])["features_out"] >= 3
    bad = {**body, "steps": [{"id": "scale", "params": {"method": "magic"}}]}
    assert client.put("/api/v1/preprocessing/configs", json=bad, headers=HEADERS).status_code == 422

    removed = client.delete(f"{url}?confirm=table", headers=HEADERS)
    assert removed.status_code == 204, removed.text  # splits go with the dataset
    assert client.get("/api/v1/preprocessing/configs").json()  # configurations stay


def test_statistics_api_explains_unsuitable_tests(client):
    dataset = make(client, "tabular", {"t.csv": CSV.encode()}, "table", task_type="binary", target_columns=["label"])
    url = f"/api/v1/datasets/{dataset['id']}"
    names = {v["name"]: v["kind"] for v in client.get(f"{url}/variables").json()}
    assert names["age"] == "numeric" and names["color"] == "categorical"
    made = split(client, dataset["id"])
    described = client.post(f"{url}/statistics", json={"variable": "age", "split_id": made["id"]}, headers=HEADERS).json()
    assert described["count"] == made["summary"]["parts"]["train"]["samples"]
    assert any(f["key"] == "beta" and f["unsuitable"] for f in described["fits"])
    report = client.post(f"{url}/gof", json={"variable": "age", "key": "beta"}, headers=HEADERS).json()
    assert all(r["status"] == "not_applicable" and "between 0 and 1" in r["reason"] for r in report["results"])
    fitted = client.post(f"{url}/fit", json={"variable": "age", "key": "normal"}, headers=HEADERS).json()
    assert "p_value" not in fitted and fitted["qq"]["available"]
    assert client.post(f"{url}/fit", json={"variable": "color", "key": "normal"}, headers=HEADERS).status_code == 422


def test_text_dataset_has_derived_variables_and_previews(client):
    dataset = make(client, "text", {"r.jsonl": JSONL.encode()}, "text", task_type="multilabel",
                   target_columns=["tags"], text_columns=["review"])
    variables = [v["name"] for v in client.get(f"/api/v1/datasets/{dataset['id']}/variables").json()]
    assert "review: words" in variables
    made = split(client, dataset["id"])
    result = preview(client, dataset["id"], made["id"], [{"id": "imbalance", "enabled": True}])
    assert result["examples"] and result["classes"]["weights"]
    refused = preview(client, dataset["id"], made["id"],
                      [{"id": "imbalance", "enabled": True, "params": {"method": "oversample"}}], expect=422)
    assert "multilabel" in refused["detail"]


def test_identifier_columns_are_flagged_but_measurements_are_not():
    from classyra.services.preprocessing import _looks_like_identifier

    assert _looks_like_identifier("code", pd.Series([f"A{i}" for i in range(30)], dtype=object), True)
    assert _looks_like_identifier("customer_id", pd.Series(np.arange(30.0)), False)
    assert not _looks_like_identifier("price", pd.Series(np.linspace(0, 1, 30)), False)
    assert not _looks_like_identifier("paid", pd.Series(np.arange(30.0)), False)
