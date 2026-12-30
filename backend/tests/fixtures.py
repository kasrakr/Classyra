"""Small generated files. Nothing here is real dataset content."""

import io
import json
import zipfile

from openpyxl import Workbook
from PIL import Image

from .conftest import HEADERS, wait_for

CSV = "id,age,color,label\n" + "".join(f"{i:03d},{20 + i % 7},{'red' if i % 2 else 'blue'},{'yes' if i % 3 else 'no'}\n" for i in range(30))
JSONL = "".join(
    json.dumps({"review": f"this is review number {i} about a product", "tags": ["a"] if i % 2 else ["a", "b"]}) + "\n"
    for i in range(20)
)


def xlsx_bytes():
    book = Workbook()
    sheet = book.active
    sheet.title = "data"
    sheet.append(["x", "kind"])
    for i in range(12):
        sheet.append([i, "a" if i % 2 else "b"])
    book.create_sheet("other").append(["only", "header"])
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def image_bytes(color, size=(40, 30), kind="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, kind)
    return buffer.getvalue()


def zip_bytes(members: dict):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def image_zip():
    members = {f"pets/cat/{i}.png": image_bytes((200, i * 20, 0)) for i in range(4)}
    members |= {f"pets/dog/{i}.png": image_bytes((0, i * 20, 200)) for i in range(3)}
    members |= {"pets/dog/broken.png": b"not an image", "pets/readme.txt": b"hi", "__MACOSX/pets/cat/._0.png": b"x"}
    return zip_bytes(members)


def fashionpedia_inbox(inbox):
    """Two splits, a garment and a part, one crowd mask, and several invalid annotations."""
    categories = [
        {"id": 0, "name": "shirt, blouse", "supercategory": "upperbody"},
        {"id": 6, "name": "pants", "supercategory": "lowerbody"},
        {"id": 31, "name": "sleeve", "supercategory": "garment parts"},
    ]
    attributes = [{"id": 115, "name": "symmetrical", "supercategory": "silhouette"},
                  {"id": 295, "name": "plain", "supercategory": "textile pattern"}]
    polygon = [[5, 5, 40, 5, 40, 40, 5, 40]]

    def ann(i, image, category, attrs, **extra):
        return {"id": i, "image_id": image, "category_id": category, "attribute_ids": attrs,
                "bbox": [5, 5, 35, 35], "segmentation": polygon, "iscrowd": 0, **extra}

    def split(name, image_ids, annotations):
        data = {
            "categories": categories,
            "attributes": attributes,
            "licenses": [{"id": 1, "name": "test license"}],
            "images": [{"id": i, "file_name": f"img{i}.jpg", "width": 60, "height": 60, "license": 1,
                        "original_url": f"https://example.invalid/{i}"} for i in image_ids],
            "annotations": annotations,
        }
        (inbox / f"instances_attributes_{name}2020.json").write_text(json.dumps(data))

    inbox.mkdir(parents=True, exist_ok=True)
    split("train", [1, 2, 9], [
        ann(10, 1, 0, [115, 295]), ann(11, 1, 6, []), ann(12, 1, 31, [295]), ann(13, 2, 0, [115]),
        ann(14, 2, 6, [295], iscrowd=1, segmentation={"size": [60, 60], "counts": [0, 3600]}),
        ann(15, 99, 0, []), ann(16, 2, 77, []), ann(17, 2, 0, [999]), ann(18, 2, 0, [], bbox=[5, 5, 0, 4]),
        ann(19, 9, 0, []),  # image file absent
    ])
    split("val", [3], [ann(20, 3, 0, [115]), ann(21, 3, 6, [])])
    jpg = image_bytes((120, 130, 140), (60, 60), "JPEG")
    (inbox / "train2020.zip").write_bytes(zip_bytes({"train/img1.jpg": jpg, "train/img2.jpg": jpg}))
    # The official validation images sit in a folder named "test".
    (inbox / "val_test2020.zip").write_bytes(zip_bytes({"test/img3.jpg": jpg}))


def upload(client, modality, files):
    declared = [{"name": name, "size_bytes": len(data)} for name, data in files.items()]
    session = client.post("/api/v1/imports", json={"modality": modality, "files": declared}, headers=HEADERS)
    assert session.status_code == 201, session.text
    session = session.json()
    for file, data in zip(session["files"], files.values(), strict=True):
        url = f"/api/v1/imports/{session['id']}/files/{file['file_id']}"
        assert client.put(url, content=data, headers=HEADERS).status_code == 200
    return session["id"]


def run(client, url, body, expect="succeeded"):
    response = client.post(f"/api/v1{url}", json=body, headers=HEADERS)
    assert response.status_code == 202, response.text
    task = wait_for(client, response.json()["task_id"], "succeeded", "failed", "cancelled", timeout=90)
    assert task["state"] == expect, task
    return task


def inspect(client, import_id, expect="succeeded"):
    run(client, f"/imports/{import_id}/inspect", {}, expect)
    return client.get(f"/api/v1/imports/{import_id}").json()["report"]


def preview(client, import_id, **config):
    return client.post(f"/api/v1/imports/{import_id}/preview", json={"config": config}, headers=HEADERS).json()


def register(client, import_id, name, expect="succeeded", **config):
    task = run(client, f"/imports/{import_id}/register", {"name": name, "config": config}, expect)
    if expect != "succeeded":
        return task
    return client.get(f"/api/v1/datasets/{task['result_ref']}").json()
