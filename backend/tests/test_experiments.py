"""Experiment Management: tracking from both engines, restart, files, filters, comparison, re-runs and reports."""

import io
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader

from classyra.main import create_app
from classyra.services import charts

from .conftest import HEADERS
from .test_training import evaluate, finish, request, split, start, table

DEEP = {"training": {"epochs": 2, "batch_size": 16, "device": "cpu"}}


def get(client, url, status=200):
    response = client.get(f"/api/v1{url}")
    assert response.status_code == status, response.text
    return response.json()


def post(client, url, body, status):
    response = client.post(f"/api/v1{url}", json=body, headers=HEADERS)
    assert response.status_code == status, response.text
    return response.json()


def patch(client, url, body):
    assert client.patch(f"/api/v1{url}", json=body, headers=HEADERS).status_code == 204


def trained(client, **extra):
    dataset = table(client)
    made = split(client, dataset)
    body = request(dataset, made, "logistic_regression", **extra)
    return dataset, made, finish(client, start(client, body))


def test_both_engines_record_provenance_resources_and_files(client):
    dataset, made, first = trained(client, run_name="baseline", notes="first try", objective="Tell c0 from c1")
    second = finish(client, start(client, request(dataset, made, "dl_mlp", **DEEP)))
    for run in (first, second):
        origin = run["provenance"]
        assert origin["recorded_at_training"] and origin["dataset"]["version"] == 1
        assert origin["dataset"]["fingerprint"] and origin["files"]["table_sha256"]
        assert origin["split"]["parts"]["val"]["identity"]
        assert run["environment"]["python"] and run["environment"]["pandas"] and run["environment"]["deterministic"]
        assert run["duration_seconds"] >= 0 and run["metrics"]["timing"]["validation"]["ms_per_sample"] >= 0
        files = get(client, f"/runs/{run['id']}/artifacts")
        assert {"model", "log", "chart_data", "chart_metric_profile", "predictions_val"} <= {f["kind"] for f in files}
        assert all(f["status"] == "ok" for f in files)
    assert first["name"] == "baseline" and first["notes"] == "first try"
    assert "preprocessor" in first["files"]
    assert "loss" in [c["id"] for c in get(client, f"/runs/{second['id']}/charts")]
    experiment = get(client, f"/experiments/{first['experiment_id']}")
    assert experiment["objective"] == "Tell c0 from c1" and experiment["intent"]["model_key"] == "logistic_regression"


def test_history_survives_restart_and_filters(settings):
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as client:
        dataset, made, run = trained(client, run_name="keep me")
        finish(client, start(client, request(dataset, made, "decision_tree")))
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as client:
        everything = get(client, "/history")
        assert everything["total"] == everything["all"] == 2
        assert get(client, "/history?model_key=decision_tree")["total"] == 1
        assert get(client, "/history?q=keep")["items"][0]["id"] == run["id"]
        assert get(client, "/history?state=failed")["total"] == 0
        assert get(client, "/history?modality=tabular&task_type=binary")["total"] == 2
        assert get(client, f"/history?dataset_id={dataset['id']}&since=2000-01-01")["total"] == 2
        assert get(client, "/history?until=2000-01-01")["total"] == 0
        assert get(client, "/history?minimum=1.01")["total"] == 0
        scores = [r["metric"] for r in get(client, "/history?sort=metric")["items"]]
        assert scores == sorted(scores, reverse=True)
        assert get(client, f"/runs/{run['id']}")["name"] == "keep me"
        assert get(client, f"/runs/{run['id']}/charts")


def test_missing_and_changed_files_are_not_offered(client, settings):
    _, _, run = trained(client)
    files = {f["kind"]: f for f in get(client, f"/runs/{run['id']}/artifacts")}
    url = f"/runs/{run['id']}/artifacts/"
    assert client.get(f"/api/v1{url}{files['log']['id']}").status_code == 200
    folder = settings.artifact_root / "runs" / run["id"]
    (folder / "log.txt").unlink()
    with (folder / "model.joblib").open("ab") as file:
        file.write(b"x")
    after = {f["kind"]: f["status"] for f in get(client, f"/runs/{run['id']}/artifacts")}
    assert after["log"] == "missing" and after["model"] == "changed"
    assert get(client, url + files["log"]["id"], 409)["code"] == "artifact_missing"
    assert get(client, url + files["model"]["id"], 409)["code"] == "artifact_changed"


def test_baseline_deltas_and_comparison_warnings(client):
    dataset, made, first = trained(client)
    second = finish(client, start(client, request(dataset, made, "decision_tree", imbalance="class_weight")))
    other = split(client, dataset, name="other", seed=7)
    third = finish(client, start(client, request(dataset, other, "logistic_regression")))
    patch(client, f"/runs/{second['id']}", {"baseline": True})
    patch(client, f"/runs/{first['id']}", {"baseline": True})
    assert not get(client, f"/runs/{second['id']}")["baseline"]  # only one per dataset and target
    result = post(client, "/comparisons", {"run_ids": [first["id"], second["id"], third["id"]]}, 200)
    assert result["baseline_run_id"] == first["id"] and not result["comparable"]
    by_id = {r["run_id"]: r for r in result["runs"]}
    assert by_id[second["id"]]["deltas"] and by_id[third["id"]]["deltas"] is None
    assert "split" in by_id[third["id"]]["differs_from_baseline"]
    assert any("imbalance" in c for c in result["cautions"])


def test_rerun_makes_a_new_run_and_refuses_changed_data(client, settings):
    _, _, run = trained(client)
    plan = get(client, f"/runs/{run['id']}/rerun")
    assert plan["possible"] and not plan["changes"]
    again = finish(client, post(client, f"/runs/{run['id']}/rerun", {"name": "again"}, 202))
    assert again["id"] != run["id"] and again["parent_run_id"] == run["id"] and again["name"] == "again"
    assert again["metrics"]["val"] == run["metrics"]["val"]
    assert get(client, f"/runs/{run['id']}")["finished_at"] == run["finished_at"]
    stored = next(Path(settings.dataset_root).rglob("data.parquet"))
    with stored.open("ab") as file:
        file.write(b"x")
    blocked = get(client, f"/runs/{run['id']}/rerun")
    assert not blocked["possible"] and "different" in blocked["blockers"][0]
    assert post(client, f"/runs/{run['id']}/rerun", {}, 409)["code"] == "rerun_blocked"


def test_rerun_needs_changed_environment_to_be_accepted(client):
    _, _, run = trained(client)
    with client.app.state.sessions.begin() as session:
        from classyra.db import models

        record = session.get(models.ExperimentRun, run["id"])
        record.env_json = record.env_json | {"scikit_learn": "0.1"}
    assert get(client, f"/runs/{run['id']}/rerun")["changes"][0]["then"] == "0.1"
    assert post(client, f"/runs/{run['id']}/rerun", {}, 409)["code"] == "rerun_changes_not_accepted"
    finish(client, post(client, f"/runs/{run['id']}/rerun", {"accept_changes": True}, 202))


def test_html_and_pdf_reports_hold_the_measured_values(client, settings):
    _, _, run = trained(client, notes="<script>alert(1)</script> my note")
    run = evaluate(client, run["id"])
    made = post(client, f"/runs/{run['id']}/reports", {}, 201)
    files = {r["format"]: client.get(f"/api/v1/runs/{run['id']}/artifacts/{r['id']}").content for r in made}
    page = files["html"].decode()
    accuracy = next(m["value"] for m in run["test"]["metrics"] if m["name"] == "accuracy")
    for text in ("Measured results", "Configuration (what was asked for", "Notes written by you", "Caveats",
                 "Dataset provenance", f"{accuracy:.4f}", "<svg"):
        assert text in page
    assert "<script>" not in page and "http://" not in page.replace("http://www.w3.org", "")
    words = "".join(p.extract_text() for p in PdfReader(io.BytesIO(files["pdf"])).pages)
    assert "Measured results" in words and f"{accuracy:.4f}" in words and run["id"] in words
    assert [r["available"] for r in get(client, "/reports")] == [True, True]
    assert client.delete(f"/api/v1/experiments/{run['experiment_id']}", headers=HEADERS).status_code == 204
    assert not (settings.report_root / run["id"]).exists() and get(client, "/reports") == []


def test_failed_runs_keep_a_summary_and_chart_text_is_escaped(client):
    _, _, run = trained(client)
    with client.app.state.sessions.begin() as session:
        from classyra.db import models

        record = session.get(models.ExperimentRun, run["id"])
        record.state, record.error_json = "failed", {"detail": "Ran out of memory."}
    assert get(client, "/history?state=failed&q=memory")["items"][0]["failure"] == "Ran out of memory."
    made = post(client, f"/runs/{run['id']}/reports", {"formats": ["html"]}, 201)
    page = client.get(f"/api/v1/runs/{run['id']}/artifacts/{made[0]['id']}").text
    assert "This run did not succeed: Ran out of memory." in page

    hostile = "<script>x</script>"
    drawn = charts.svg({"id": "c", "title": hostile, "kind": "bar", "labels": [hostile], "y_max": 1,
                        "series": [{"name": hostile, "values": [0.5]}]})
    assert "<script>" not in drawn
