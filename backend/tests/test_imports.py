import json

from pathlib import Path

from .conftest import HEADERS, sse_events, wait_for
from .fixtures import (CSV, JSONL, fashionpedia_inbox, image_zip, inspect, preview, register, run, upload,
                       xlsx_bytes, zip_bytes)


def test_tabular_import_to_catalog(client, settings):
    import_id = upload(client, "tabular", {"my data.csv": CSV.encode()})
    assert client.get("/api/v1/datasets").json()["total"] == 0  # not available before registration
    report = inspect(client, import_id)
    assert report["profile"]["rows"] == 30
    bad = preview(client, import_id, task_type="binary", target_columns=["id"])
    assert bad["errors"]
    good = preview(client, import_id, task_type="binary", target_columns=["label"])
    assert good["distribution"] == {"yes": 20, "no": 10} and len(good["rows"]) == 20
    dataset = register(client, import_id, "Ages", task_type="binary", target_columns=["label"])
    assert dataset["status"] == "ready" and dataset["sample_count"] == 30 and dataset["feature_count"] == 3
    assert len(dataset["fingerprint"]) == 64 and Path(dataset["storage_path"], "data.parquet").is_file()
    assert client.get(f"/api/v1/imports/{import_id}").status_code == 404
    page = client.get(f"/api/v1/datasets/{dataset['id']}/samples?limit=2&offset=1").json()
    assert page["total"] == 30 and page["items"][0]["values"]["id"] == "001"
    assert page["items"][0]["labels"] == {"label": ["yes"]}
    no = next(c for c in dataset["label_fields"][0]["classes"] if c["name"] == "no")
    assert client.get(f"/api/v1/datasets/{dataset['id']}/samples?class_id={no['id']}").json()["total"] == 10

    again = upload(client, "tabular", {"renamed.csv": CSV.encode()})
    inspect(client, again)
    other = register(client, again, "Ages 2", task_type="binary", target_columns=["label"])
    assert other["fingerprint"] == dataset["fingerprint"]  # same content, whatever the file is called
    assert "already registered as “Ages”" in " ".join(other["warnings"])


def test_task_events_show_real_import_stages(client):
    import_id = upload(client, "tabular", {"a.csv": CSV.encode()})
    task = run(client, f"/imports/{import_id}/inspect", {})
    stages = [e["data"]["stage"] for e in sse_events(client.get(f"/api/v1/tasks/{task['id']}/events").text)]
    assert stages[0] == "Queued" and "Validating" in stages and stages[-1] == "Succeeded"


def test_failed_inspection_is_reported_and_retryable(client):
    import_id = upload(client, "text", {"bad.jsonl": b"{oops\n"})
    task = run(client, f"/imports/{import_id}/inspect", {}, expect="failed")
    assert "Line 1" in task["error"]["detail"]
    assert client.get(f"/api/v1/imports/{import_id}").json()["report"] is None
    refused = client.post(f"/api/v1/imports/{import_id}/register",
                          json={"name": "x", "config": {}}, headers=HEADERS)
    assert refused.json()["code"] == "not_inspected"
    assert client.delete(f"/api/v1/imports/{import_id}", headers=HEADERS).status_code == 204


def test_failed_registration_leaves_nothing_behind(client, settings):
    import_id = upload(client, "tabular", {"a.csv": CSV.encode()})
    inspect(client, import_id)
    task = register(client, import_id, "bad", expect="failed", task_type="binary", target_columns=["id"])
    assert "exactly 2" in task["error"]["detail"]
    assert client.get("/api/v1/datasets").json()["total"] == 0
    assert not list(settings.dataset_root.iterdir())
    assert register(client, import_id, "fixed", task_type="binary", target_columns=["label"])["status"] == "ready"


def test_text_multilabel_and_xlsx(client):
    import_id = upload(client, "text", {"r.jsonl": JSONL.encode()})
    assert inspect(client, import_id)["profile"]["text_candidates"] == ["review"]
    config = dict(task_type="multilabel", target_columns=["tags"], text_columns=["review"])
    shown = preview(client, import_id, **config)
    assert shown["distribution"] == {"a": 20, "b": 10} and shown["columns"] == ["review", "tags"]
    dataset = register(client, import_id, "Reviews", **config)
    assert dataset["task_type"] == "multilabel" and dataset["class_count"] == 2

    import_id = upload(client, "tabular", {"b.xlsx": xlsx_bytes()})
    assert inspect(client, import_id)["source"]["sheets"] == ["data", "other"]
    assert register(client, import_id, "Sheet", task_type="binary", target_columns=["kind"])["sample_count"] == 12


def test_upload_rules(client, settings):
    def create(modality, *files):
        body = {"modality": modality, "files": [{"name": n, "size_bytes": s} for n, s in files]}
        return client.post("/api/v1/imports", json=body, headers=HEADERS).json()

    assert create("tabular", ("a.xls", 4))["code"] == "xls"
    assert create("tabular", ("a.txt", 4))["code"] == "file_type"
    assert create("tabular", ("../a.csv", 4))["code"] == "unsafe_name"
    assert create("image", ("a.rar", 4))["code"] == "file_type"
    assert create("tabular", ("a.csv", settings.max_upload_bytes + 1))["code"] == "too_large"
    session = create("tabular", ("a.csv", 4))
    url = f"/api/v1/imports/{session['id']}/files/0"
    assert client.put(url, content=b"12345", headers=HEADERS).json()["code"] == "too_large"
    assert client.put(url, content=b"12", headers=HEADERS).json()["code"] == "incomplete"
    inspect_url = f"/api/v1/imports/{session['id']}/inspect"
    assert client.post(inspect_url, json={}, headers=HEADERS).json()["code"] == "not_received"
    assert client.get("/api/v1/imports/..%2F..").status_code == 404


def test_image_zip_and_folder(client):
    import_id = upload(client, "image", {"pets.zip": image_zip()})
    report = inspect(client, import_id)
    assert report["class_counts"] == {"cat": 4, "dog": 3} and report["image_count"] == 7
    shown = preview(client, import_id)
    assert len(shown["images"]) == 7
    thumb = client.get(f"/api/v1/imports/{import_id}/images/0")
    assert thumb.headers["content-type"] == "image/jpeg"
    dataset = register(client, import_id, "Pets")
    assert dataset["task_type"] == "binary" and dataset["sample_count"] == 7
    sample = client.get(f"/api/v1/datasets/{dataset['id']}/samples").json()["items"][0]
    assert sample["path"] == "pets/cat/0.png" and sample["has_image"]
    for variant, status in [("thumb", 200), ("source", 200), ("crop", 404)]:
        url = f"/api/v1/datasets/{dataset['id']}/samples/{sample['id']}/image?variant={variant}"
        assert client.get(url).status_code == status

    from .fixtures import image_bytes

    folder = {f"root/{c}/{i}.png": image_bytes((i, n, 0)) for n, c in enumerate("xy") for i in range(2)}
    import_id = upload(client, "image", folder)
    assert inspect(client, import_id)["class_counts"] == {"x": 2, "y": 2}

    hostile = upload(client, "image", {"evil.zip": zip_bytes({"../../x/a.png": b"1"})})
    assert "Unsafe path" in run(client, f"/imports/{hostile}/inspect", {}, "failed")["error"]["detail"]


def test_fashionpedia(client, settings):
    status = client.get("/api/v1/fashionpedia/status").json()
    assert status["state"] == "not_downloaded" and "train2020.zip" in status["missing"]
    fashionpedia_inbox(settings.fashionpedia_inbox)
    assert client.get("/api/v1/fashionpedia/status").json()["state"] == "ready_to_import"

    import_id = upload(client, "fashionpedia", {})
    report = inspect(client, import_id)
    info = report["fashionpedia"]
    assert info["annotations"] == 7 and info["images"] == 3 and info["crowd"] == 1
    left_out = " ".join(report["warnings"])
    for reason in ("unknown image", "unknown category", "unknown attribute", "empty bounding box", "file is missing"):
        assert reason in left_out

    assert preview(client, import_id)["distribution"] == {"shirt, blouse": 3, "pants": 2}
    assert preview(client, import_id, include_parts=True, include_crowd=True)["labeled"] == 7
    assert client.get(f"/api/v1/imports/{import_id}/images/0").status_code == 200

    dataset = register(client, import_id, "Fashionpedia", task_type="multiclass", include_parts=True)
    assert dataset["sample_count"] == 6 and dataset["modality"] == "image"
    fields = {f["name"]: f for f in dataset["label_fields"]}
    assert {c["external_id"] for c in fields["category"]["classes"]} == {0, 6, 31}
    assert {(c["external_id"], c["name"], c["support"]) for c in fields["attributes"]["classes"]} == {
        (115, "symmetrical", 3), (295, "plain", 2)
    }
    assert "CC BY 4.0" in dataset["license_note"]

    items = client.get(f"/api/v1/datasets/{dataset['id']}/samples?limit=50").json()["items"]
    first = client.get(f"/api/v1/datasets/{dataset['id']}/samples/{items[0]['id']}").json()
    instance = first["instance"]
    assert (instance["image_id"], instance["annotation_id"], instance["category_id"]) == (1, 10, 0)
    assert [a["external_id"] for a in instance["attributes"]] == [115, 295]
    assert instance["bbox"] == [5, 5, 35, 35] and instance["segmentation_points"] == 4
    assert instance["image_license"] == "test license" and first["group_key"] == "1"
    groups = {client.get(f"/api/v1/datasets/{dataset['id']}/samples/{i['id']}").json()["group_key"] for i in items}
    assert groups == {"1", "2", "3"}
    base = f"/api/v1/datasets/{dataset['id']}/samples/{items[0]['id']}/image?variant="
    for variant in ("thumb", "source", "crop", "mask"):
        assert client.get(base + variant).status_code == 200, variant
    # No image was copied out of the inbox.
    assert not list(Path(dataset["storage_path"]).rglob("img*.jpg"))

    (settings.fashionpedia_inbox / "val_test2020.zip").rename(settings.fashionpedia_inbox / "moved.zip")
    assert client.get(f"/api/v1/datasets/{dataset['id']}").json()["status"] == "source_missing"


def test_rename_and_the_two_removals(client, settings):
    run(client, "/datasets/synthetic", {"name": "Blobs", "samples": 50, "classes": 3})
    item = client.get("/api/v1/datasets").json()["items"][0]
    assert item["source"] == "synthetic" and item["task_type"] == "multiclass"
    url = f"/api/v1/datasets/{item['id']}"
    renamed = client.patch(url, json={"name": "Renamed"}, headers=HEADERS).json()
    assert renamed["name"] == "Renamed" and renamed["updated_at"] >= renamed["created_at"]
    assert renamed["fingerprint"] == item["fingerprint"]

    assert client.delete(f"{url}/files?confirm=nope", headers=HEADERS).json()["code"] == "not_confirmed"
    assert client.delete(f"{url}/files?confirm=Renamed", headers=HEADERS).status_code == 204
    gone = client.get(url).json()
    assert gone["status"] == "files_removed" and not Path(gone["storage_path"]).exists()
    assert client.delete(f"{url}?confirm=Renamed", headers=HEADERS).status_code == 204
    assert client.get(url).status_code == 404


def test_removing_the_record_keeps_files(client):
    task = run(client, "/datasets/synthetic", {"name": "Keep", "samples": 20})
    url = f"/api/v1/datasets/{task['result_ref']}"
    path = Path(client.get(url).json()["storage_path"])
    assert client.delete(f"{url}?confirm=Keep", headers=HEADERS).status_code == 204
    assert (path / "data.parquet").is_file()


def test_cancel_import_task(client):
    response = client.post("/api/v1/tasks/test", json={"steps": 200, "delay_ms": 100}, headers=HEADERS)
    import_id = upload(client, "tabular", {"a.csv": CSV.encode()})
    queued = client.post(f"/api/v1/imports/{import_id}/inspect", json={}, headers=HEADERS).json()["task_id"]
    assert client.delete(f"/api/v1/imports/{import_id}", headers=HEADERS).json()["code"] == "import_busy"
    assert client.post(f"/api/v1/tasks/{queued}/cancel", headers=HEADERS).json()["state"] == "cancelled"
    client.post(f"/api/v1/tasks/{response.json()['task_id']}/cancel", headers=HEADERS)
    wait_for(client, response.json()["task_id"], "cancelled")
    assert client.delete(f"/api/v1/imports/{import_id}", headers=HEADERS).status_code == 204


def test_rare_fashionpedia_attributes_can_be_left_out(client, settings):
    fashionpedia_inbox(settings.fashionpedia_inbox)
    path = settings.fashionpedia_inbox / "instances_attributes_train2020.json"
    data = json.loads(path.read_text())
    data["attributes"].append({"id": 300, "name": "rare", "supercategory": "nickname"})
    data["annotations"][0]["attribute_ids"].append(300)
    path.write_text(json.dumps(data))
    import_id = upload(client, "fashionpedia", {})
    inspect(client, import_id)
    dataset = register(client, import_id, "Fashionpedia", task_type="multilabel", include_parts=True,
                       min_attribute_support=2)
    fields = {f["name"]: f for f in dataset["label_fields"]}
    assert {c["external_id"] for c in fields["attributes"]["classes"]} == {115, 295}
    assert dataset["summary"]["attributes_below_support"] == 1
