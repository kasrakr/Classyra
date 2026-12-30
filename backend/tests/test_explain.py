"""Grad-CAM heatmaps for image models and SHAP values for tables and text."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from .conftest import HEADERS
from .fixtures import image_bytes
from .test_deep import colors, deep
from .test_evaluation import pictures
from .test_training import finish, make, request, split, start, table
from .test_deep import texts

torch = pytest.importorskip("torch")


def decode(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def upload(name="x.png", color=(220, 10, 10)):
    return {"name": name, "data": base64.b64encode(image_bytes(color)).decode("ascii")}


def test_the_map_follows_the_pixels_that_drive_the_score():
    """A network built so that the score is the brightness of red: only the red square may light up."""
    from torch import nn

    from classyra.dl import gradcam

    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            convolution = nn.Conv2d(3, 1, 1, bias=False)
            convolution.weight.data = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
            self.features = nn.Sequential(convolution, nn.MaxPool2d(2))
            for parameter in self.parameters():
                parameter.requires_grad = False  # a frozen backbone must still give a map

        def forward(self, x):
            return self.features(x).mean(dim=(2, 3))

    pixels = torch.zeros(3, 16, 16)
    pixels[0, :8, 8:] = 1.0
    cam = gradcam.heatmap(Red(), pixels, 0)
    assert cam.shape == (8, 8) and cam[:4, 4:].min() == 1.0 and cam[4:].max() == 0 and cam[:4, :4].max() == 0
    assert not gradcam.heatmap(Red(), pixels, 0, sign=-1.0).any()  # nothing raises the opposite score


@pytest.mark.parametrize("name", ["resnet18", "mobilenet_v3_small"])
def test_pretrained_architectures_have_a_target_layer(name):
    from classyra.dl import gradcam
    from classyra.dl.models import torchvision_model

    torch.manual_seed(0)
    model = torchvision_model(name, 3, pretrained=False, freeze=True)
    cam = gradcam.heatmap(model, torch.randn(3, 64, 64), 1)
    assert cam.shape == (2, 2) and np.isfinite(cam).all() and cam.min() >= 0 and cam.max() <= 1


@pytest.mark.parametrize("task", ["multiclass", "binary"])
def test_explaining_a_saved_image_model(client, task):
    dataset = colors(client) if task == "multiclass" else make(
        client, "image", {"c.zip": pictures()}, "two colors", task_type="binary")
    made = split(client, dataset)
    steps = [{"id": "resize", "params": {"size": 32}}]
    run = finish(client, start(client, deep(dataset, made, "dl_cnn", steps=steps,
                                            params={"base_channels": 8, "blocks": 2})))
    url = f"/api/v1/runs/{run['id']}"
    schema = client.get(f"{url}/prediction-schema").json()
    assert schema["explain"] == {"available": True, "method": "grad-cam", "reason": None}

    response = client.post(f"{url}/explanations", json={"image": upload()}, headers=HEADERS)
    assert response.status_code == 200, response.text
    found = response.json()
    assert found["label"] == found["predicted"][0] and found["map_size"] == [8, 8] and found["layer"] == "features"
    assert decode(found["overlay"]).size == decode(found["view"]).size == (320, 320)
    other = next(c for c in found["classes"] if c != found["label"])
    second = client.post(f"{url}/explanations", json={"image": upload(), "label": other}, headers=HEADERS).json()
    assert second["label"] == other and second["score"] <= found["score"]

    sample = client.get(f"/api/v1/datasets/{dataset['id']}/samples").json()["items"][0]
    by_row = client.post(f"{url}/explanations", json={"sample_id": sample["id"]}, headers=HEADERS)
    assert by_row.status_code == 200, by_row.text

    for body, code in (({}, "invalid_input"), ({"image": upload(), "sample_id": 1}, "invalid_input"),
                       ({"image": upload(), "label": "nope"}, "unknown_class"),
                       ({"row": {"a": 1}}, "invalid_input"),
                       ({"sample_id": 10**9}, "sample_not_found")):
        assert client.post(f"{url}/explanations", json=body, headers=HEADERS).json()["code"] == code, body


def test_a_model_without_convolutions_says_why(client):
    dataset = make(client, "image", {"c.zip": pictures()}, "two colors", task_type="binary")
    made = split(client, dataset)
    run = finish(client, start(client, request(dataset, made, "logistic_regression", representation="color")))
    url = f"/api/v1/runs/{run['id']}"
    assert "convolution" in client.get(f"{url}/prediction-schema").json()["explain"]["reason"]
    refused = client.post(f"{url}/explanations", json={"image": upload()}, headers=HEADERS)
    assert refused.status_code == 422 and refused.json()["code"] == "not_explainable"


def additive(found) -> float:
    return found["base"] + sum(f["contribution"] for f in found["features"])


@pytest.mark.parametrize("inputs", [5, 20])
def test_shapley_values_of_a_linear_score_are_exact(inputs):
    """For a linear function each input's value is weight times its distance from the background."""
    from classyra.ml import shapley

    rng = np.random.default_rng(1)
    weights, x, background = rng.normal(size=(3, inputs))
    found, base, full, exact, _ = shapley.values(
        lambda masks: np.where(masks, x, background) @ weights, inputs, budget=400)
    assert exact == (inputs <= shapley.EXACT_UP_TO)
    assert found == pytest.approx(weights * (x - background)) and base + found.sum() == pytest.approx(full)


def test_shapley_values_split_an_interaction_evenly_and_sampling_adds_up():
    from classyra.ml import shapley

    both = lambda masks: (masks[:, 0] & masks[:, 1]).astype(float)  # noqa: E731
    found = shapley.values(both, 3, budget=100)[0]
    assert found == pytest.approx([0.5, 0.5, 0.0])
    found, base, full, exact, orders = shapley.values(both, 30, budget=6000)
    assert not exact and orders and found.sum() == pytest.approx(full - base) == 1
    assert found[:2] == pytest.approx([0.5, 0.5], abs=0.1) and np.abs(found[2:]).max() == 0


@pytest.mark.parametrize("model", ["logistic_regression", "random_forest", "dl_mlp"])
def test_explaining_a_table_row(client, model):
    dataset = table(client, classes=3, rows=240)
    made = split(client, dataset)
    build = deep if model.startswith("dl_") else request
    run = finish(client, start(client, build(dataset, made, model)))
    url = f"/api/v1/runs/{run['id']}"
    row = {"a": 6.2, "b": 0.0, "color": "red"}  # column "a" alone decides the class
    predicted = client.post(f"{url}/predictions", json={"rows": [row]}, headers=HEADERS).json()["items"][0]

    found = client.post(f"{url}/explanations", json={"row": row}, headers=HEADERS)
    assert found.status_code == 200, found.text
    found = found.json()
    assert found["method"] == "shap" and found["exact"] and found["label"] == predicted["labels"][0]
    assert found["score"] == pytest.approx(predicted["top"][0]["score"], abs=1e-4)
    assert additive(found) == pytest.approx(found["score"], abs=1e-6)
    assert found["features"][0]["name"] == "a" and found["features"][0]["contribution"] > 0.3

    sample = client.get(f"/api/v1/datasets/{dataset['id']}/samples").json()["items"][0]
    by_row = client.post(f"{url}/explanations", json={"sample_id": sample["id"]}, headers=HEADERS)
    assert by_row.status_code == 200, by_row.text
    assert additive(by_row.json()) == pytest.approx(by_row.json()["score"], abs=1e-6)
    missing = client.post(f"{url}/explanations", json={"row": {"a": 1}}, headers=HEADERS)
    assert missing.json()["code"] == "schema_mismatch"


@pytest.mark.parametrize("model", ["logistic_regression", "dl_textcnn", "dl_bilstm"])
def test_explaining_a_text(client, model):
    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    extra = ({"params": {"max_length": 16}, "training": {"monitor": "f1_micro"}} if model.startswith("dl_") else {})
    build = deep if model.startswith("dl_") else request
    run = finish(client, start(client, build(dataset, made, model, **extra)))
    url = f"/api/v1/runs/{run['id']}"
    sample = client.get(f"/api/v1/datasets/{dataset['id']}/samples").json()["items"][0]
    by_row = client.post(f"{url}/explanations", json={"sample_id": sample["id"]}, headers=HEADERS)
    assert by_row.status_code == 200, by_row.text
    for text in ("one two", " ".join(f"word{i}" for i in range(200))):
        found = client.post(f"{url}/explanations", json={"text": text}, headers=HEADERS)
        assert found.status_code == 200, found.text
        found = found.json()
        assert additive(found) == pytest.approx(found["score"], abs=1e-6) and len(found["parts"]) <= 60
        assert " ".join(p["text"] for p in found["parts"]) == text
