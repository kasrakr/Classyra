"""Experiment export and import."""

import io
import json
import zipfile

from .conftest import HEADERS
from .test_training import evaluate, finish, make, request, split, start, table


def export(client, experiment_id) -> bytes:
    response = client.get(f"/api/v1/experiments/{experiment_id}/export")
    assert response.status_code == 200, response.text
    return response.content


def load(client, content: bytes):
    return client.post("/api/v1/experiments/import", content=content,
                       headers=HEADERS | {"Content-Type": "application/zip"})


def edited(content: bytes, change) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    records = json.loads(files["experiment.json"])
    change(records, files)
    files["experiment.json"] = json.dumps(records).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return out.getvalue()


def trained(client):
    dataset = table(client, rows=200)
    made = split(client, dataset)
    run = finish(client, start(client, request(dataset, made, "logistic_regression")))
    evaluate(client, run["id"])
    return dataset, made, client.get(f"/api/v1/runs/{run['id']}").json()


def test_export_holds_records_but_no_data_or_model(client):
    _, _, run = trained(client)
    content = export(client, run["experiment_id"])
    names = zipfile.ZipFile(io.BytesIO(content)).namelist()
    assert sorted(names) == ["experiment.json", f"predictions/{run['id']}-test.npz",
                             f"predictions/{run['id']}-val.npz"]


def test_a_deleted_experiment_comes_back_with_its_numbers(client, settings):
    _, _, run = trained(client)
    before = client.get(f"/api/v1/runs/{run['id']}/evaluation?part=test").json()
    content = export(client, run["experiment_id"])
    assert load(client, content).json()["code"] == "already_imported"

    assert client.delete(f"/api/v1/experiments/{run['experiment_id']}", headers=HEADERS).status_code == 204
    response = load(client, content)
    assert response.status_code == 201, response.text
    found = client.get(f"/api/v1/experiments/{response.json()['experiment_id']}").json()
    new_id = client.get("/api/v1/runs").json()[0]["id"]
    again = client.get(f"/api/v1/runs/{new_id}").json()
    assert found and new_id != run["id"] and again["imported"] and again["artifact"] is None
    assert again["metrics"] == run["metrics"] and again["test"] == run["test"] and again["state"] == "succeeded"
    after = client.get(f"/api/v1/runs/{new_id}/evaluation?part=test").json()
    assert after["report"] == before["report"] and after["test_set"]["rows"] == before["test_set"]["rows"]
    assert client.get(f"/api/v1/runs/{new_id}/charts").json()
    # no model: cannot be scored again or predicted with, and says why
    scored = client.post(f"/api/v1/runs/{new_id}/evaluate", json={}, headers=HEADERS)
    assert scored.status_code == 409 and "Imported runs" in scored.json()["detail"]
    schema = client.get(f"/api/v1/runs/{new_id}/prediction-schema")
    assert schema.status_code == 409 and "no saved model" in schema.json()["detail"]
    assert client.get(f"/api/v1/runs/{new_id}/errors?part=test").status_code == 200
    made = client.post(f"/api/v1/runs/{new_id}/reports", json={"formats": ["html", "pdf"]}, headers=HEADERS)
    assert made.status_code == 201, made.text
    # it can be trained again, and exported again
    plan = client.get(f"/api/v1/runs/{new_id}/rerun").json()
    assert plan["possible"], plan
    repeated = client.post(f"/api/v1/runs/{new_id}/rerun", headers=HEADERS,
                           json={"name": None, "accept_changes": True})
    assert finish(client, repeated.json())["state"] == "succeeded"
    assert load(client, export(client, found["id"])).json()["code"] == "already_imported"


def test_import_needs_the_same_dataset(client):
    _, _, run = trained(client)
    content = export(client, run["experiment_id"])

    def elsewhere(records, files):
        records["dataset"]["fingerprint"] = "0" * 64

    response = load(client, edited(content, elsewhere))
    assert response.status_code == 409 and response.json()["code"] == "dataset_missing"


def test_altered_and_malformed_archives_are_refused_without_leaving_anything(client, settings):
    _, _, run = trained(client)
    content = export(client, run["experiment_id"])
    client.delete(f"/api/v1/experiments/{run['experiment_id']}", headers=HEADERS)

    def moved_rows(records, files):
        parts = records["split"]["parts"]
        records["split"]["parts"] = parts[::-1]

    def bad_predictions(records, files):
        name = next(n for n in files if n.endswith("-test.npz"))
        files[name] = b"not an array"

    def unknown_model(records, files):
        records["runs"][0]["model_key"] = "something"

    def path_in_id(records, files):
        records["runs"][0]["id"] = "../../../../etc/passwd-------------"

    def extra_field(records, files):
        records["runs"][0]["rel_path"] = "../x"

    for change in (moved_rows, bad_predictions, unknown_model, path_in_id, extra_field):
        response = load(client, edited(content, change))
        assert response.status_code == 422, (change.__name__, response.text)
    assert load(client, b"nonsense").status_code == 422
    assert client.get("/api/v1/experiments").json() == []
    runs = settings.artifact_root / "runs"
    assert not runs.exists() or not list(runs.iterdir())


def test_a_deep_run_and_its_resume_link_travel(client):
    dataset = table(client, rows=200)
    made = split(client, dataset)
    run = finish(client, start(client, request(dataset, made, "dl_mlp", training={"epochs": 3, "batch_size": 16})))
    content = export(client, run["experiment_id"])
    client.delete(f"/api/v1/experiments/{run['experiment_id']}", headers=HEADERS)
    assert load(client, content).status_code == 201
    listed = client.get("/api/v1/runs").json()[0]
    again = client.get(f"/api/v1/runs/{listed['id']}").json()
    assert any("outputs match" in line["message"] for line in again["logs"]) and "logs" not in again["provenance"]["imported"]
    assert listed["imported"] and again["files"] == [] and again["metrics"]["history"] == run["metrics"]["history"]
    with zipfile.ZipFile(io.BytesIO(export(client, again["experiment_id"]))) as archive:
        logs = json.loads(archive.read("experiment.json"))["runs"][0]["logs"]
    assert any("outputs match" in line["message"] for line in logs)  # the log survives a second trip
