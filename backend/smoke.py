"""End-to-end smoke test of the core workflows against a real Classyra server.

    python smoke.py            # temporary library, removed afterwards
    python smoke.py --keep DIR # keep the library in DIR so you can open it in the app

It starts `python -m classyra` on a free port, works only through the HTTP API, restarts the server and
checks that what was made is still there. Every file it imports is generated here: SYNTHETIC TEST FIXTURES,
including the Fashionpedia-format files, which contain no Fashionpedia data. The numbers it prints say
that the workflows run, not that any model is good.
"""

import argparse
import base64
import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

SHAPES = ("circle", "square", "triangle")


class Api:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}/api/v1"

    def call(self, method: str, url: str, body=None, raw: bytes | None = None, expect: int | None = None):
        headers = {"X-Classyra-Client": "smoke"}
        data = raw
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        request = urllib.request.Request(self.base + url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status, content, kind = response.status, response.read(), response.headers.get_content_type()
        except urllib.error.HTTPError as error:
            status, content, kind = error.code, error.read(), "application/json"
        if (expect and status != expect) or (not expect and status >= 400):
            raise AssertionError(f"{method} {url} -> {status}: {content[:600]!r}")
        if kind.endswith("json"):
            return json.loads(content) if content else None
        return content

    def get(self, url, **kw):
        return self.call("GET", url, **kw)

    def post(self, url, body=None, **kw):
        return self.call("POST", url, body={} if body is None else body, **kw)

    def task(self, url: str, body=None, timeout: float = 600) -> dict:
        """Starts something that runs as a task and waits for it to succeed."""
        return self.wait(self.post(url, body), timeout)

    def wait(self, started: dict, timeout: float = 600) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            task = self.get(f"/tasks/{started['task_id']}")
            if task["state"] in ("succeeded", "failed", "cancelled", "interrupted"):
                assert task["state"] == "succeeded", f"task {task['state']}: {task.get('error')}"
                return task | started
            time.sleep(0.2)
        raise AssertionError("task did not finish in time")


class Server:
    def __init__(self, root: Path):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.root, self.process = root, None
        self.log = root / "server-output.txt"
        self.env = os.environ | {
            "CLASSYRA_PORT": str(self.port), "CLASSYRA_HOST": "127.0.0.1",
            "CLASSYRA_DATA_DIR": str(root / "data"), "CLASSYRA_ARTIFACT_ROOT": str(root / "artifacts"),
            "CLASSYRA_REPORT_ROOT": str(root / "reports"), "CLASSYRA_DATABASE_PATH": str(root / "data" / "classyra.db"),
            "CLASSYRA_DATASET_ROOT": str(root / "data" / "datasets"),
        }
        self.api = Api(self.port)

    def start(self) -> Api:
        with self.log.open("ab") as output:
            self.process = subprocess.Popen([sys.executable, "-m", "classyra"], cwd=Path(__file__).parent,
                                            env=self.env, stdout=output, stderr=subprocess.STDOUT)
        for _ in range(300):
            assert self.process.poll() is None, f"the server stopped; see {self.log}"
            try:
                self.api.get("/health")
                return self.api
            except (OSError, AssertionError):
                time.sleep(0.2)
        raise AssertionError("the server did not answer")

    def crash(self) -> None:
        """No chance to clean up, as with a power cut or an ended process."""
        self.process.kill()
        self.process.wait(20)

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.kill()


# ---- synthetic fixtures ----

def shape_png(shape: str, seed: int, size=(64, 64), kind="PNG") -> bytes:
    rng = random.Random(seed)
    image = Image.new("RGB", size, tuple(rng.randint(200, 255) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    x, y, r = rng.randint(24, 40), rng.randint(24, 40), rng.randint(14, 22)
    color = {"circle": (200, 40, 40), "square": (40, 140, 60), "triangle": (40, 60, 200)}[shape]
    if shape == "circle":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
    elif shape == "square":
        draw.rectangle([x - r, y - r, x + r, y + r], fill=color)
    else:
        draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=color)
    buffer = io.BytesIO()
    image.save(buffer, kind)
    return buffer.getvalue()


def table_csv(rows=240) -> bytes:
    rng = random.Random(0)
    lines = ["width,height,colour,label"]
    for i in range(rows):
        label = ("low", "mid", "high")[i % 3]
        centre = i % 3 * 2.5
        lines.append(f"{centre + rng.gauss(0, 1):.3f},{rng.gauss(0, 1):.3f},{rng.choice(['red', 'blue'])},{label}")
    return "\n".join(lines).encode()


def text_csv(rows=160) -> bytes:
    rng = random.Random(1)
    words = {"positive": ["great", "lovely", "excellent", "happy"], "negative": ["poor", "awful", "broken", "sad"]}
    filler = ["the", "item", "arrived", "today", "and", "it", "was", "box"]
    lines = ["review,sentiment"]
    for i in range(rows):
        label = ("positive", "negative")[i % 2]
        text = rng.sample(filler, 4) + rng.sample(words[label], 2)
        rng.shuffle(text)
        lines.append(f"{' '.join(text)} {i},{label}")
    return "\n".join(lines).encode()


def fashionpedia_fixture(inbox: Path, per_split=(36, 12)) -> None:
    """Files in the official layout with drawn shapes in place of photographs."""
    categories = [{"id": 0, "name": "shirt, blouse", "supercategory": "upperbody"},
                  {"id": 6, "name": "pants", "supercategory": "lowerbody"},
                  {"id": 10, "name": "dress", "supercategory": "wholebody"}]
    attributes = [{"id": 115, "name": "symmetrical", "supercategory": "silhouette"},
                  {"id": 295, "name": "plain", "supercategory": "textile pattern"}]
    inbox.mkdir(parents=True, exist_ok=True)
    number = 100
    for name, count, folder, archive in (("train", per_split[0], "train", "train2020.zip"),
                                         ("val", per_split[1], "test", "val_test2020.zip")):
        images, annotations, files = [], [], {}
        for index in range(count):
            number += 1
            images.append({"id": number, "file_name": f"img{number}.jpg", "width": 180, "height": 60, "license": 1,
                           "original_url": f"https://example.invalid/{number}"})
            canvas = Image.new("RGB", (180, 60), "white")
            for side, (category, shape) in enumerate(((0, "circle"), (6, "square"), (10, "triangle"))):
                canvas.paste(Image.open(io.BytesIO(shape_png(shape, number * 3 + side))).resize((60, 60)), (side * 60, 0))
                left = side * 60
                marks = [a for a, on in ((115, index % 2 == side), (295, index % 3 != side)) if on] or [115]
                annotations.append({"id": number * 10 + side, "image_id": number, "category_id": category,
                                    "attribute_ids": marks, "bbox": [left + 2, 2, 56, 56], "iscrowd": 0,
                                    "segmentation": [[left + 2, 2, left + 58, 2, left + 58, 58, left + 2, 58]]})
            buffer = io.BytesIO()
            canvas.save(buffer, "JPEG")
            files[f"{folder}/img{number}.jpg"] = buffer.getvalue()
        (inbox / f"instances_attributes_{name}2020.json").write_text(json.dumps(
            {"categories": categories, "attributes": attributes, "licenses": [{"id": 1, "name": "synthetic fixture"}],
             "images": images, "annotations": annotations}))
        with zipfile.ZipFile(inbox / archive, "w") as packed:
            for member, data in files.items():
                packed.writestr(member, data)


# ---- steps shared by the workflows ----

def import_dataset(api: Api, modality: str, name: str, files: dict[str, bytes], **config) -> dict:
    session = api.post("/imports", {"modality": modality,
                                    "files": [{"name": n, "size_bytes": len(d)} for n, d in files.items()]})
    for file, data in zip(session["files"], files.values(), strict=True):
        api.call("PUT", f"/imports/{session['id']}/files/{file['file_id']}", raw=data)
    api.task(f"/imports/{session['id']}/inspect")
    done = api.task(f"/imports/{session['id']}/register", {"name": name, "config": config})
    return api.get(f"/datasets/{done['result_ref']}")


def make_split(api: Api, dataset: dict, name="split", **body) -> dict:
    body = {"name": name, "strategy": "stratified", "ratios": [0.6, 0.2, 0.2], **body}
    return api.post(f"/datasets/{dataset['id']}/splits", body)


def train(api: Api, dataset: dict, split: dict, model: str, **extra) -> dict:
    body = {"dataset_id": dataset["id"], "split_id": split["id"], "model_key": model, **extra}
    checked = api.post("/runs/check", body)
    assert checked["ok"], checked["problems"]
    started = api.post("/runs", body)
    api.wait(started, timeout=900)
    run = api.get(f"/runs/{started['run_id']}")
    assert run["state"] == "succeeded", run["error"]
    return run


def test_scores(api: Api, run: dict) -> dict:
    api.task(f"/runs/{run['id']}/evaluate")
    run = api.get(f"/runs/{run['id']}")
    assert run["test"] and run["test"]["samples"] > 0
    api.get(f"/runs/{run['id']}/evaluation?part=test")
    return run


def balanced(run: dict, part="val") -> str:
    report = run["test"] if part == "test" else run["metrics"]["val"]
    value = next((m["value"] for m in report["metrics"] if m["name"] == "balanced_accuracy"), None)
    return "n/a" if value is None else f"{value:.3f}"


# ---- the workflows ----

def tabular(api: Api, made: dict) -> str:
    dataset = import_dataset(api, "tabular", "Smoke table (synthetic)", {"measurements.csv": table_csv()},
                             task_type="multiclass", target_columns=["label"])
    assert {v["name"] for v in api.get(f"/datasets/{dataset['id']}/variables")} >= {"width", "height"}
    split = make_split(api, dataset)
    steps = [{"id": "scale", "params": {"method": "standard"}}]
    api.post(f"/datasets/{dataset['id']}/preprocessing/preview", {"split_id": split["id"], "steps": steps})
    first = train(api, dataset, split, "logistic_regression", steps=steps, experiment_name="Smoke: table",
                  objective="Check the whole path", run_name="first", notes="synthetic fixture")
    first = test_scores(api, first)
    plan = api.get(f"/runs/{first['id']}/rerun")
    assert plan["possible"], plan["blockers"]
    again = api.post(f"/runs/{first['id']}/rerun", {"name": "repeat", "accept_changes": bool(plan["changes"])})
    api.wait(again)
    compared = api.post("/comparisons", {"run_ids": [first["id"], again["run_id"]], "part": "val",
                                         "baseline_run_id": first["id"]})
    reports = api.post(f"/runs/{first['id']}/reports", {"formats": ["html", "pdf"]})
    predicted = api.post(f"/runs/{first['id']}/predictions",
                         {"csv": "width,height,colour\n0.1,0.2,red\n5.2,0.1,blue\n"})
    made["runs"] += [first["id"], again["run_id"]]
    made["reports"] += [(r["run_id"], r["id"], r["format"]) for r in reports]
    assert compared and predicted
    return f"validation {balanced(first)}, test {balanced(first, 'test')}, repeat and HTML+PDF report made"


def image_folder(api: Api, made: dict) -> str:
    files = {f"shapes/{shape}/{i}.png": shape_png(shape, i * 3 + n)
             for n, shape in enumerate(SHAPES) for i in range(24)}
    dataset = import_dataset(api, "image", "Smoke shapes (synthetic)", files)
    samples = api.get(f"/datasets/{dataset['id']}/samples?limit=12")
    assert samples["total"] == 72 and len(samples["items"]) == 12, "samples are paged"
    thumb = api.get(f"/datasets/{dataset['id']}/samples/{samples['items'][0]['id']}/image?variant=thumb")
    assert thumb[:2] == b"\xff\xd8" or thumb[:4] == b"\x89PNG"
    split = make_split(api, dataset)
    run = train(api, dataset, split, "dl_cnn", experiment_name="Smoke: custom CNN",
                steps=[{"id": "resize", "params": {"size": 32}}], params={"base_channels": 8, "blocks": 2},
                training={"epochs": 6, "batch_size": 8, "learning_rate": 0.01, "device": "cpu"})
    assert run["telemetry"]["epochs"], "training curves"
    assert api.get(f"/runs/{run['id']}/charts")
    run = test_scores(api, run)
    images = [{"name": f"new-{s}.png", "data": base64.b64encode(shape_png(s, 9000 + n)).decode()}
              for n, s in enumerate(SHAPES)]
    assert len(api.post(f"/runs/{run['id']}/predictions", {"images": images})["items"]) == 3
    made["runs"].append(run["id"])
    made["image_run"], made["images"], made["image_dataset"] = run["id"], images, (dataset["id"],
                                                                                 samples["items"][0]["id"])
    return f"{len(run['telemetry']['epochs'])} epochs, test {balanced(run, 'test')}, predicted 3 new images"


def text(api: Api, made: dict) -> str:
    dataset = import_dataset(api, "text", "Smoke reviews (synthetic)", {"reviews.csv": text_csv()},
                             task_type="binary", text_columns=["review"], target_columns=["sentiment"])
    split = make_split(api, dataset)
    run = train(api, dataset, split, "svm", representation="tfidf", experiment_name="Smoke: text")
    run = test_scores(api, run)
    assert len(api.post(f"/runs/{run['id']}/predictions",
                        {"texts": ["great lovely box", "awful broken item", "the box"]})["items"]) == 3
    made["runs"].append(run["id"])
    return f"validation {balanced(run)}, test {balanced(run, 'test')}, batch of 3 predicted"


def fashionpedia(api: Api, made: dict, root: Path) -> str:
    fashionpedia_fixture(root / "data" / "inbox" / "fashionpedia")
    session = api.post("/imports", {"modality": "fashionpedia"})
    api.task(f"/imports/{session['id']}/inspect")
    done = api.task(f"/imports/{session['id']}/register",
                    {"name": "Smoke Fashionpedia-format fixture", "config": {"task_type": "multiclass"}})
    dataset = api.get(f"/datasets/{done['result_ref']}")
    first = api.get(f"/datasets/{dataset['id']}/samples?limit=1")["items"][0]
    assert api.get(f"/datasets/{dataset['id']}/samples/{first['id']}/image?variant=crop"), "instance crop"
    words = []
    for field in ("category", "attributes"):
        split = make_split(api, dataset, name=field, strategy="group", field=field)
        run = train(api, dataset, split, "dl_cnn", experiment_name=f"Smoke: Fashionpedia {field}",
                    steps=[{"id": "resize", "params": {"size": 32}}], params={"base_channels": 4, "blocks": 2},
                    training={"epochs": 3, "batch_size": 8, "device": "cpu"})
        expected = "multilabel" if field == "attributes" else "multiclass"
        assert run["summary"]["task"] == expected, run["summary"]["task"]
        test_scores(api, run)
        made["runs"].append(run["id"])
        words.append(f"{field}: {run['summary']['task']}")
    return "grouped by source image; " + ", ".join(words)


def interrupted(api: Api, server: "Server", made: dict) -> str:
    """A run that was training when the backend died must say so afterwards, not stay "running"."""
    dataset = next(d for d in api.get("/datasets")["items"] if d["name"].startswith("Smoke table"))
    split = api.get(f"/datasets/{dataset['id']}/splits")[0]
    started = api.post("/runs", {"dataset_id": dataset["id"], "split_id": split["id"], "model_key": "dl_mlp",
                                 "training": {"epochs": 1000, "batch_size": 4, "early_stopping": False,
                                              "device": "cpu"}})
    deadline = time.monotonic() + 120
    while not (api.get(f"/runs/{started['run_id']}")["telemetry"] or {}).get("epochs"):
        assert time.monotonic() < deadline, "training did not start"
        time.sleep(0.2)
    server.crash()
    server.start()
    deadline = time.monotonic() + 90
    while (state := api.get(f"/runs/{started['run_id']}")["state"]) in ("running", "cancelling", "queued"):
        assert time.monotonic() < deadline, f"still {state} after the restart"
        time.sleep(0.5)
    assert state == "interrupted", state
    assert api.get(f"/tasks/{started['task_id']}")["state"] == "interrupted"
    files = api.get(f"/runs/{started['run_id']}/artifacts")
    assert not any(f["kind"] == "model" for f in files), "no half-made model is offered"
    plan = api.get(f"/runs/{started['run_id']}/rerun")
    assert plan["resume"]["possible"], plan["resume"]
    resumed = api.post(f"/runs/{started['run_id']}/resume", {"name": None, "accept_changes": True})
    deadline = time.monotonic() + 120
    while not any("Resumed after epoch" in line["message"] for line in api.get(f"/runs/{resumed['run_id']}")["logs"]):
        assert time.monotonic() < deadline, "the run did not resume"
        time.sleep(0.2)
    api.post(f"/tasks/{resumed['task_id']}/cancel", {})
    while api.get(f"/runs/{resumed['run_id']}")["state"] in ("running", "cancelling", "queued"):
        assert time.monotonic() < deadline, "the resumed run did not stop"
        time.sleep(0.2)
    return "crashed while training; reads as interrupted, offers no model, and resumes from its checkpoint"


def snapshot(api: Api, made: dict) -> dict:
    """Everything that has to survive a restart, read back in full."""
    seen = {"datasets": sorted(d["id"] for d in api.get("/datasets")["items"]),
            "history": api.get("/history?limit=500")["total"], "reports": len(api.get("/reports"))}
    for run_id in made["runs"]:
        run = api.get(f"/runs/{run_id}")
        assert run["state"] == "succeeded", run["state"]
        files = api.get(f"/runs/{run_id}/artifacts")
        assert files and all(f["status"] == "ok" for f in files), files
        for item in files:
            api.get(f"/runs/{run_id}/artifacts/{item['id']}")
        seen[run_id] = (run["metrics"], run["test"], api.get(f"/runs/{run_id}/charts"),
                        sorted(f["sha256"] for f in files))
    for run_id, report_id, kind in made["reports"]:
        body = api.get(f"/runs/{run_id}/artifacts/{report_id}")
        assert body[:5] == b"%PDF-" if kind == "pdf" else b"Measured results" in body
    dataset_id, sample_id = made["image_dataset"]
    assert api.get(f"/datasets/{dataset_id}/samples/{sample_id}/image?variant=thumb")
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", type=Path, help="keep the library in this folder (it must be empty or new)")
    args = parser.parse_args()
    root = args.keep or Path(tempfile.mkdtemp(prefix="classyra-smoke-"))
    root.mkdir(parents=True, exist_ok=True)
    if args.keep and any(root.iterdir()):
        parser.error(f"{root} is not empty")
    server, made, failed = Server(root), {"runs": [], "reports": []}, []

    def step(label: str, work) -> None:
        started = time.monotonic()
        try:
            detail = work()
            print(f"PASS  {label}  ({time.monotonic() - started:.0f} s)  {detail}", flush=True)
        except Exception as error:  # report it and go on, so that one failure does not hide the others
            failed.append(label)
            print(f"FAIL  {label}: {error}", flush=True)

    try:
        api = server.start()
        step("1 table: import to report", lambda: tabular(api, made))
        step("2 image folder: custom CNN to prediction", lambda: image_folder(api, made))
        step("3 text: vectorize to batch prediction", lambda: text(api, made))
        step("4 Fashionpedia format: category and attributes", lambda: fashionpedia(api, made, root))

        def restart() -> str:
            before = snapshot(api, made)
            server.stop()
            server.start()
            after = snapshot(api, made)
            assert before == after, "something changed across the restart"
            assert len(api.post(f"/runs/{made['image_run']}/predictions", {"images": made["images"]})["items"]) == 3
            return (f"{len(made['runs'])} runs, {len(after['datasets'])} datasets, {after['reports']} reports "
                    "unchanged; saved checkpoint reloaded")

        step("5 restart: everything still there", restart)
        step("6 crash during training", lambda: interrupted(server.api, server, made))
    finally:
        server.stop()
        if not args.keep and not failed:
            shutil.rmtree(root, ignore_errors=True)
    if failed:
        print(f"\n{len(failed)} workflow(s) failed. Server output: {server.log}")
        return 1
    print("\nAll workflows passed on synthetic fixtures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
