"""Metrics on edge cases, thresholds, evaluation views, comparison, saved models and prediction export."""

import base64
import csv
import io

import numpy as np
import pytest

from classyra.ml import curves, metrics
from classyra.services import evaluation

from .conftest import HEADERS, wait_for
from .fixtures import image_bytes, zip_bytes
from .test_training import evaluate, finish, make, request, split, start, table, value


def reason(report, name):
    return next(m["na_reason"] for m in report["metrics"] if m["name"] == name)


def test_single_class_rows_give_reasons_not_zeros():
    scores = np.array([[0.9, 0.1], [0.8, 0.2]])
    report = metrics.single_label(np.array([0, 0]), np.array([0, 0]), scores, True, ["no", "yes"], 1)
    for name in ("precision_positive", "recall_positive", "f1_positive", "roc_auc", "average_precision", "mcc"):
        assert value(report, name) is None and reason(report, name), name
    assert report["per_class"][1]["precision"] is None and value(report, "accuracy") == 1
    drawn = curves.build(np.array([0, 0]), scores, ["no", "yes"], 1, False)
    assert not drawn["roc"] and "one class" in drawn["reason"]


def test_a_class_never_predicted_makes_macro_precision_undefined():
    report = metrics.single_label(np.array([0, 1, 2]), np.array([0, 0, 2]), None, False, list("abc"), None)
    assert value(report, "precision_macro") is None and "“b”" in reason(report, "precision_macro")
    assert value(report, "f1_macro") is not None and report["per_class"][1]["f1"] == 0  # this zero is real
    for name in ("log_loss", "brier_score", "roc_auc_ovr_macro", "top_2_accuracy"):
        assert value(report, name) is None and reason(report, name)
    assert report["calibration"] is None


def test_multiclass_top_k_one_vs_rest_and_calibration():
    truth = np.array([0, 1, 2, 3, 0, 1])
    scores = np.full((6, 4), 0.1)
    scores[np.arange(6), [0, 1, 2, 3, 1, 0]] = 0.7
    report = metrics.single_label(truth, scores.argmax(1), scores, True, list("abcd"), None)
    assert value(report, "top_2_accuracy") >= value(report, "accuracy")
    assert value(report, "roc_auc_ovr_macro") is not None and value(report, "average_precision_macro") is not None
    assert report["calibration"]["ece"] == pytest.approx(abs(4 / 6 - 0.7), abs=1e-5)
    assert len(curves.build(truth, scores, list("abcd"), None, False)["roc"]) == 4


def test_multilabel_labels_without_positives():
    truth = np.array([[1, 0], [1, 0], [0, 0]])
    predicted = np.array([[1, 0], [0, 0], [0, 0]])
    report = metrics.multi_label(truth, predicted, predicted * 0.9, ["x", "y"], probabilities=True)
    assert report["per_class"][1] | {} and report["per_class"][1]["recall"] is None
    assert report["labels_without_positives"] == 1 and value(report, "f1_samples") is None
    assert value(report, "hamming_loss") == pytest.approx(1 / 6, abs=1e-5)


def test_thresholds_are_tuned_per_label_and_kept_where_impossible():
    info = {"multilabel": True, "classes": ["x", "y"], "positive": None}
    truth = np.array([[1, 0], [1, 0], [0, 0], [0, 0]])
    scores = np.array([[0.4, 0.2], [0.35, 0.9], [0.2, 0.1], [0.1, 0.3]])
    values, notes = evaluation.tune(truth, scores, info)
    assert 0.2 < values[0] <= 0.35 and values[1] == 0.5 and "y" in notes[0]
    assert evaluation.decide({"scores": scores, "predicted": None}, info, values)[:, 0].tolist() == [1, 1, 0, 0]


def get(client, url, status=200):
    response = client.get(f"/api/v1{url}")
    assert response.status_code == status, response.text
    return response.json()


def post(client, url, body, status=200):
    response = client.post(f"/api/v1{url}", json=body, headers=HEADERS)
    assert response.status_code == status, response.text
    return response.json()


def analyse(client, run_id, what, state="succeeded"):
    started = post(client, f"/runs/{run_id}/analyses", {"what": what}, 202)
    task = wait_for(client, started["task_id"], "succeeded", "failed", timeout=120)
    assert task["state"] == state, task
    return task


@pytest.mark.parametrize("model", ["logistic_regression", "dl_mlp"])
def test_binary_run_from_evaluation_to_exported_prediction(client, settings, model):
    dataset = table(client, rows=240)
    made = split(client, dataset)
    extra = {"training": {"epochs": 8, "batch_size": 16, "learning_rate": 0.02}} if model.startswith("dl_") else {}
    run = finish(client, start(client, request(dataset, made, model, **extra)))
    run_id = run["id"]
    assert not any(f.startswith("predictions") for f in run["files"])

    view = get(client, f"/runs/{run_id}/evaluation")
    assert view["samples"] and view["report"]["metrics"] == run["metrics"]["val"]["metrics"]
    assert view["curves"]["roc"] and view["sweep"] and view["distribution"]["scores"]
    assert view["context"]["dataset_fingerprint"] and view["test_set"]["scored"]
    untested = get(client, f"/runs/{run_id}/evaluation?part=test")
    assert untested["report"] is None and "not been scored" in untested["reason"]

    high = get(client, f"/runs/{run_id}/evaluation?thresholds=custom&threshold=0.99")
    assert sum(high["distribution"]["predicted"][1:]) <= view["distribution"]["predicted"][1]
    tuned = get(client, f"/runs/{run_id}/evaluation?thresholds=tuned")
    assert "validation" in tuned["thresholds"]["source"] and len(tuned["thresholds"]["values"]) == 1

    evaluate(client, run_id)
    test = get(client, f"/runs/{run_id}/evaluation?part=test&thresholds=tuned")
    assert test["thresholds"]["values"] == tuned["thresholds"]["values"] and test["sweep"] is None
    assert get(client, f"/runs/{run_id}/evaluation?part=test&thresholds=custom&threshold=0.3", 422)["code"] \
        == "threshold_on_test"

    wrong = get(client, f"/runs/{run_id}/errors?show=all&limit=5")
    assert wrong["total"] == view["report"]["samples"] and set(wrong["items"][0]["input"]["values"]) == {"a", "b", "color"}
    confidences = [i["scores"][0]["score"] for i in wrong["items"]]
    assert confidences == sorted(confidences, reverse=True)

    analyse(client, run_id, "importance")
    importance = get(client, f"/runs/{run_id}/evaluation")["importance"]
    assert importance["items"][0]["name"] == "a" and importance["items"][0]["mean"] > 0.1

    described = get(client, f"/runs/{run_id}/prediction-schema")
    assert [c["name"] for c in described["columns"]] == ["a", "b", "color"]
    assert set(described["columns"][2]["values"]) == {"red", "blue"} and described["calibration"]["evaluated"]
    made_now = post(client, f"/runs/{run_id}/predictions",
                    {"csv": "a,b,color,note\n3.1,0,red,=cmd()\n-0.2,0,blue,x\n", "thresholds": "tuned"})
    assert [i["labels"][0] for i in made_now["items"]] == ["c1", "c0"] and "note" in made_now["warnings"][0]
    assert made_now["model"]["run_id"] == run_id and made_now["predicted_at"] and made_now["score_kind"] == "probability"

    exported = client.get(f"/api/v1/runs/{run_id}/predictions/{made_now['id']}/download?format=csv")
    rows = list(csv.DictReader(io.StringIO(exported.text)))
    assert len(rows) == 2 and rows[0]["predicted"] == "c1" and "probability_uncalibrated:c1" in rows[0]
    assert rows[0]["input:note"] == "'=cmd()" and rows[0]["model_sha256"] == made_now["model"]["sha256"]
    assert client.get(f"/api/v1/runs/{run_id}/predictions/{made_now['id']}/download?format=json").json() == made_now
    assert get(client, f"/runs/{run_id}/predictions/nope/download", 404)

    bad = post(client, f"/runs/{run_id}/predictions", {"rows": [{"a": "x", "b": 1, "color": "red"}]}, 422)
    assert "needs numbers" in bad["detail"]
    assert "missing" in post(client, f"/runs/{run_id}/predictions", {"rows": [{"a": 1}]}, 422)["detail"]
    post(client, f"/runs/{run_id}/predictions", {"texts": ["hello"]}, 422)

    # a saved model that is not the one Classyra wrote is never loaded
    stored = next((settings.artifact_root / "runs" / run_id).glob("best.pt" if extra else "model.joblib"))
    stored.write_bytes(stored.read_bytes() + b"x")
    assert post(client, f"/runs/{run_id}/predictions", {"rows": [{"a": 1, "b": 1, "color": "red"}]}, 409)["code"] \
        == "artifact_changed"


def test_comparison_says_when_runs_are_not_comparable(client):
    dataset = table(client, classes=3, rows=240)
    first, second = split(client, dataset), split(client, dataset, name="other", seed=7)
    a = finish(client, start(client, request(dataset, first, "logistic_regression")))
    b = finish(client, start(client, request(dataset, first, "random_forest", params={"n_estimators": 10})))
    c = finish(client, start(client, request(dataset, second, "logistic_regression")))
    same = post(client, "/comparisons", {"run_ids": [a["id"], b["id"]]})
    assert same["comparable"] and not same["mismatches"]
    assert same["runs"][0]["test_set"]["identity"] == same["runs"][1]["test_set"]["identity"]
    other = post(client, "/comparisons", {"run_ids": [a["id"], c["id"]]})
    assert not other["comparable"] and any("splits" in m for m in other["mismatches"])
    unscored = post(client, "/comparisons", {"run_ids": [a["id"], b["id"]], "part": "test"})
    assert any("Not scored" in m for m in unscored["mismatches"])
    post(client, "/comparisons", {"run_ids": [a["id"], a["id"]]}, 422)
    analyse(client, a["id"], "learning_curve")
    curve = get(client, f"/runs/{a['id']}/evaluation")["learning_curve"]
    assert len(curve["points"]) == 5 and curve["points"][-1]["val"] is not None


def pictures():
    files = {}
    for name, rgb in (("red", (220, 30, 30)), ("blue", (30, 30, 220))):
        for i in range(12):
            files[f"{name}/{i}.png"] = image_bytes(color=(rgb[0], rgb[1] + i * 3, rgb[2]))
    return zip_bytes(files)


@pytest.mark.parametrize("model", ["logistic_regression", "dl_cnn"])
def test_image_predictions(client, model):
    dataset = make(client, "image", {"c.zip": pictures()}, "colors", task_type="binary")
    made = split(client, dataset)
    extra = {}
    if model == "dl_cnn":
        extra = {"training": {"epochs": 6, "batch_size": 8, "learning_rate": 0.01},
                 "params": {"base_channels": 8, "blocks": 2},
                 "steps": [{"id": "resize", "params": {"size": 32}}]}
    run = finish(client, start(client, request(dataset, made, model, **extra)))
    blue = base64.b64encode(image_bytes(color=(30, 40, 220))).decode()
    result = post(client, f"/runs/{run['id']}/predictions", {"images": [{"name": "b.png", "data": blue}]})
    assert result["items"][0]["labels"] == ["blue"] and result["items"][0]["input"] == {"file": "b.png"}
    junk = base64.b64encode(b"not an image").decode()
    post(client, f"/runs/{run['id']}/predictions", {"images": [{"name": "j.png", "data": junk}]}, 422)
    analyse(client, run["id"], "importance", state="failed")


@pytest.mark.parametrize("model", ["logistic_regression", "dl_textcnn"])
def test_multilabel_text_predictions_have_per_label_thresholds(client, model):
    from .test_deep import texts

    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    extra = {"training": {"epochs": 8, "batch_size": 16, "learning_rate": 0.02}} if model.startswith("dl_") else {}
    run = finish(client, start(client, request(dataset, made, model, **extra)))
    view = get(client, f"/runs/{run['id']}/evaluation?thresholds=tuned")
    assert len(view["thresholds"]["values"]) == len(view["classes"]) and view["curves"]["pr"][0]["name"].startswith("all")
    result = post(client, f"/runs/{run['id']}/predictions", {"texts": ["good cheap"], "thresholds": "tuned"})
    labels = result["items"][0]["per_label"]
    assert len(labels) == len(view["classes"]) and {"score", "threshold", "assigned"} <= set(labels[0])
    assert get(client, f"/runs/{run['id']}/errors?show=all")["items"][0]["input"]["text"]


def test_runs_without_stored_rows_are_flagged_and_can_be_scored_again(client, settings):
    from classyra.db import models

    dataset = table(client, rows=240)
    made = split(client, dataset)
    a, b = (finish(client, start(client, request(dataset, made, "logistic_regression", seed=s))) for s in (1, 2))
    with client.app.state.sessions.begin() as session:  # as an older version left it
        record = session.query(models.ArtifactReference).filter_by(owner_id=a["id"], kind="predictions_val").one()
        session.delete(record)
    view = get(client, f"/runs/{a['id']}/evaluation")
    assert not view["samples"] and "older figures" in view["reason"]
    assert get(client, f"/runs/{a['id']}/errors", 409)["code"] == "no_predictions"
    mixed = post(client, "/comparisons", {"run_ids": [a["id"], b["id"]]})
    assert not mixed["comparable"] and mixed["runs"][0]["metrics"] is None and "score it again" in mixed["mismatches"][0]
    analyse(client, a["id"], "predictions")
    assert post(client, "/comparisons", {"run_ids": [a["id"], b["id"]]})["comparable"]
