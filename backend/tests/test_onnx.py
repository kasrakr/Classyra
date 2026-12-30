"""ONNX export: the file must reproduce the saved model, and say what it expects."""

import io
import json
import zipfile

import numpy as np
import pytest

from classyra.ml import registry

from .conftest import HEADERS
from .test_deep import colors, deep, texts
from .test_evaluation import pictures
from .test_training import finish, make, request, split, start, table

onnxruntime = pytest.importorskip("onnxruntime")
CLASSICAL = [m.key for m in registry.MODELS.values() if "tabular" in m.modalities]


def exported(client, run_id):
    response = client.get(f"/api/v1/runs/{run_id}/onnx")
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        content = archive.read("model.onnx")
        card = json.loads(archive.read("classyra.json"))
        example = np.load(io.BytesIO(archive.read("example.npz")))
        # the files alone must be enough to reproduce the example
        session = onnxruntime.InferenceSession(content, providers=["CPUExecutionProvider"])
        scores = np.asarray(session.run(None, {card["input"]["name"]: example["input"]})[-1])
    if scores.ndim == 3:
        scores = scores[:, :, 1].T
    assert scores == pytest.approx(example["scores"], abs=1e-5)
    assert len(card["output"]["columns"]) == scores.shape[1] and card["checked"]["matching_rows"] >= 0.99
    return card, example


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("model", CLASSICAL)
def test_every_classical_table_model_exports(client, model, classes):
    dataset = table(client, classes=classes, rows=150)
    made = split(client, dataset)
    steps = ({"steps": [{"id": "scale", "enabled": True, "params": {"method": "minmax"}}]}
             if model == "multinomial_nb" else {})  # it refuses negative values
    run = finish(client, start(client, request(dataset, made, model, **steps)))
    card, _ = exported(client, run["id"])
    assert card["classes"] == [f"c{i}" for i in range(classes)] and set(card["output"]["columns"]) == set(card["classes"])


def test_a_numeric_table_model_holds_its_preprocessing(client):
    rng = np.random.default_rng(0)
    lines = ["a,b,label"] + [f"{i % 2 * 3 + rng.normal():.3f},{'' if i % 11 == 0 else round(rng.normal(), 3)},c{i % 2}"
                             for i in range(150)]
    dataset = make(client, "tabular", {"n.csv": "\n".join(lines).encode()}, "n", task_type="binary",
                   target_columns=["label"])
    made = split(client, dataset)
    run = finish(client, start(client, request(dataset, made, "logistic_regression")))
    card, example = exported(client, run["id"])
    assert card["input"]["holds_preprocessing"] and card["input"]["name"] == "columns"
    predicted = client.post(f"/api/v1/runs/{run['id']}/predictions", headers=HEADERS, json={"rows": [
        {"a": float(example["input"][0, 0]), "b": None}]}).json()["items"][0]
    session_scores = {card["output"]["columns"][i]: example["scores"][0, i] for i in range(2)}
    assert set(session_scores) == {s["label"] for s in predicted["top"]}


@pytest.mark.parametrize("model", ["dl_mlp", "dl_cnn", "dl_textcnn", "dl_bilstm", "logistic_regression"])
def test_other_inputs_export(client, model):
    steps, extra = {}, {}
    if model == "dl_mlp":
        dataset = table(client, classes=3, rows=150)
    elif model in ("dl_cnn", "logistic_regression"):
        dataset = colors(client)
        steps = {"steps": [{"id": "resize", "params": {"size": 32}}]}
    else:
        dataset = texts(client)
        extra = {"params": {"max_length": 16}, "training": {"monitor": "f1_micro"}}
    made = split(client, dataset, **({"strategy": "random"} if "text" in model or "lstm" in model else {}))
    build = deep if model.startswith("dl_") else request
    run = finish(client, start(client, build(dataset, made, model, **steps, **extra)))
    card, example = exported(client, run["id"])
    assert card["input"]["type"] == ("int64" if model in ("dl_textcnn", "dl_bilstm") else "float32")


def test_classical_text_and_multilabel(client):
    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    for model in ("logistic_regression", "random_forest"):
        run = finish(client, start(client, request(dataset, made, model)))
        card, _ = exported(client, run["id"])
        assert card["task"] == "multilabel" and card["input"]["vocabulary"]


def test_binary_image_export_and_unfinished_runs(client):
    dataset = make(client, "image", {"c.zip": pictures()}, "two colors", task_type="binary")
    made = split(client, dataset)
    run = finish(client, start(client, request(dataset, made, "sgd", representation="color")))
    exported(client, run["id"])
    assert client.get("/api/v1/runs/nothing/onnx").status_code == 404
