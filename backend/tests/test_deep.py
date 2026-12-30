"""The PyTorch engine: shapes, losses, a real step, checkpoints, and whole runs on small synthetic data."""

import json

import pytest
import torch

from classyra.dl import data, models, registry, trainer

from .conftest import HEADERS, wait_for
from .fixtures import fashionpedia_inbox, image_bytes, zip_bytes
from .test_training import check, evaluate, finish, make, request, split, start, table, texts, value

SHAPES = {
    "tabular": ({"features": 6}, torch.zeros(4, 6)),
    "text": ({"vocabulary": 20, "max_length": 12}, torch.tensor([[2, 3, 4] + [0] * 9] * 4)),
    "image": ({"size": 64}, torch.zeros(4, 3, 64, 64)),
}


@pytest.mark.parametrize("key", list(registry.MODELS))
def test_every_architecture_has_the_declared_output_shape(key):
    from classyra.ml.registry import resolve_params

    architecture = registry.MODELS[key]
    shape, inputs = SHAPES[architecture.modality]
    for outputs in (1, 5):
        model = architecture.build(resolve_params(architecture, {}), shape, outputs)
        assert model(inputs).shape == (4, outputs)
    described = models.describe(model)
    assert described["parameters"] == sum(p.numel() for p in model.parameters()) > 0


def test_losses_match_the_task_and_weights_come_from_training_counts():
    loss, weights = trainer.loss_for("multiclass", torch.tensor([0, 0, 0, 1]), 3, weighted=True)
    assert isinstance(loss, torch.nn.CrossEntropyLoss) and weights[2] == 0 and weights[1] == pytest.approx(3 * weights[0])
    loss, weights = trainer.loss_for("binary", torch.tensor([[1.0], [0], [0], [0]]), 1, weighted=True)
    assert isinstance(loss, torch.nn.BCEWithLogitsLoss) and weights == [3.0]
    loss, weights = trainer.loss_for("multilabel", torch.tensor([[1.0, 0], [1, 0]]), 2, weighted=False)
    assert isinstance(loss, torch.nn.BCEWithLogitsLoss) and weights is None


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw"])
def test_one_training_step_changes_the_weights_and_lowers_the_loss(optimizer):
    torch.manual_seed(0)
    model = models.MLP(3, [16], 1, 0.0, False)
    x = torch.randn(64, 3)
    y = (x[:, :1] > 0).float()
    loss = torch.nn.BCEWithLogitsLoss()
    opt = trainer.optimizer_for({"optimizer": optimizer, "learning_rate": 0.05, "weight_decay": 0.0, "momentum": 0.9},
                                model.parameters())
    before = [p.detach().clone() for p in model.parameters()]
    first = trainer.train_step(model, x, y, loss, opt, clip=1.0)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert loss(model(x), y).item() < first


def test_a_loss_that_is_not_finite_stops_the_run():
    model = models.MLP(2, [4], 1, 0.0, False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="learning rate"):
        trainer.train_step(model, torch.tensor([[float("nan"), 0.0]]), torch.zeros(1, 1), torch.nn.BCEWithLogitsLoss(),
                           opt, 0)


def test_early_stopping_keeps_the_best_epoch(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(40, 3)
    train_set = data.Rows(x, (x[:, :1] > 0).float())
    # Validation labels are the opposite, so validation gets worse as training gets better.
    val_set = data.Rows(x, (x[:, :1] <= 0).float())
    model = models.MLP(3, [8], 1, 0.0, False)
    options = {"epochs": 20, "batch_size": 8, "optimizer": "adam", "learning_rate": 0.05, "weight_decay": 0.0,
               "momentum": 0.0, "scheduler": "cosine", "early_stopping": True, "patience": 2, "monitor": "val_loss",
               "grad_clip": 0, "mixed_precision": False, "seed": 0}
    saved = {}
    engine = trainer.Trainer(model, train_set, val_set, "binary", options, torch.nn.BCEWithLogitsLoss(),
                             torch.device("cpu"), evaluate=lambda logits: {"metrics": []},
                             save=lambda name, state: trainer.checkpoint_save(tmp_path / f"{name}.pt", state))
    outcome = engine.fit()
    assert outcome["stopped_early"] and outcome["best_epoch"] == 1 and outcome["epochs_run"] == 3
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "last.pt", weights_only=True)["epoch"] == 3


def test_resumed_training_matches_uninterrupted_training(tmp_path):
    """Dropout, shuffling, the schedule and early stopping must all continue, not start again."""
    options = {"epochs": 6, "batch_size": 8, "optimizer": "adam", "learning_rate": 0.05, "weight_decay": 0.01,
               "momentum": 0.0, "scheduler": "cosine", "early_stopping": True, "patience": 6, "monitor": "val_loss",
               "grad_clip": 0, "mixed_precision": False, "seed": 3}
    torch.manual_seed(1)
    x = torch.randn(48, 3)
    rows = data.Rows(x, (x[:, :1] > 0).float())

    def engine(folder, stop=lambda: None, report=lambda event: None):
        folder.mkdir(exist_ok=True)
        torch.manual_seed(0)
        model = models.MLP(3, [16], 1, 0.5, False)
        return model, trainer.Trainer(
            model, rows, rows, "binary", options, torch.nn.BCEWithLogitsLoss(), torch.device("cpu"),
            evaluate=lambda logits: {"metrics": []}, stop=stop, report=report,
            save=lambda name, state: trainer.checkpoint_save(folder / f"{name}.pt", state))

    straight, whole = engine(tmp_path / "a")
    expected = whole.fit()

    class Stopped(Exception):
        pass

    def stop_after_three(event):
        if event["kind"] == "epoch" and event["epoch"] == 3:
            raise Stopped

    with pytest.raises(Stopped):
        engine(tmp_path / "b", report=stop_after_three)[1].fit()
    resumed, again = engine(tmp_path / "b")
    torch.manual_seed(99)  # whatever happened in between must not matter
    again.resume(torch.load(tmp_path / "b" / "last.pt", weights_only=True))
    outcome = again.fit()
    assert outcome["epochs_run"] == 6 and outcome["best_epoch"] == expected["best_epoch"]
    for key, value_ in straight.state_dict().items():
        assert torch.equal(value_, resumed.state_dict()[key]), key
    assert [r["val_loss"] for r in outcome["history"]] == [r["val_loss"] for r in expected["history"]]


def deep(dataset, made, model, **extra):
    options = {"epochs": 8, "batch_size": 16, "learning_rate": 0.02, **extra.pop("training", {})}
    return request(dataset, made, model, training=options, **extra)


def read(client, run_id):
    return client.get(f"/api/v1/runs/{run_id}").json()


def test_options_and_refusals(client):
    options = client.get("/api/v1/deep/options").json()
    assert options["devices"][0]["key"] == "cpu"
    assert {m["modality"] for m in options["architectures"]} == {"tabular", "image", "text"}
    dataset = table(client)
    made = split(client, dataset)
    assert "reads image data" in check(client, deep(dataset, made, "dl_cnn"))["problems"][0]
    assert "monitored value" in check(client, deep(dataset, made, "dl_mlp", training={"monitor": "f1_micro"}))["problems"][0]
    assert "not available" in check(client, deep(dataset, made, "dl_mlp", cross_validate=True))["problems"][0]
    if not torch.cuda.is_available():
        assert "no usable GPU" in check(client, deep(dataset, made, "dl_mlp", training={"device": "cuda"}))["problems"][0]
        warned = check(client, deep(dataset, made, "dl_mlp", training={"mixed_precision": True}))
        assert warned["ok"] and any("Mixed precision" in w for w in warned["warnings"])
    ready = check(client, deep(dataset, made, "dl_mlp"))
    assert ready["summary"]["parameters"] > 0 and ready["summary"]["loss"] == "BCEWithLogitsLoss"
    response = client.post("/api/v1/runs", json=request(dataset, made, "knn", training={"epochs": 2}), headers=HEADERS)
    assert response.status_code == 422


def test_tabular_run_end_to_end(client, settings):
    dataset = table(client, classes=3, rows=240)
    made = split(client, dataset)
    started = start(client, deep(dataset, made, "dl_mlp", imbalance="class_weight",
                                 training={"scheduler": "plateau", "grad_clip": 5.0}))
    experiments = client.get("/api/v1/experiments").json()
    assert experiments[0]["runs"] == 1  # registered before it has trained
    run = finish(client, started)
    assert run["engine"] == "deep" and run["files"] == ["checkpoint", "model", "preprocessor"]
    assert value(run["metrics"]["val"], "balanced_accuracy") > 0.6
    history = run["metrics"]["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"] and history[0]["val_loss"] is not None
    assert len(run["telemetry"]["epochs"]) == len(history) and run["telemetry"]["steps"][0]["loss"] > 0
    assert run["environment"]["torch"]
    assert run["environment"]["device"] == ("cuda" if torch.cuda.is_available() else "cpu")  # "auto" takes the GPU
    assert run["summary"]["loss"] == "CrossEntropyLoss" and len(run["summary"]["loss_weights"]) == 3
    assert [c["name"] for c in run["summary"]["label_mapping"]] == ["c0", "c1", "c2"]
    assert any("outputs match" in line["message"] for line in run["logs"])

    content = torch.load(settings.artifact_root / "runs" / run["id"] / "best.pt", weights_only=True)
    assert content["optimizer"] and content["classes"] == ["c0", "c1", "c2"]
    assert [r["id"] for r in client.get("/api/v1/runs?engine=deep").json()] == [run["id"]]
    assert client.get("/api/v1/runs?engine=classical").json() == []

    tested = evaluate(client, run["id"])
    assert tested["test"]["samples"] == 48 and tested["metrics"]["timing"]["test"]["ms_per_sample"] > 0
    for kind in ("model", "checkpoint", "preprocessor"):
        assert client.get(f"/api/v1/runs/{run['id']}/model?kind={kind}").status_code == 200

    # A changed file is not loaded.
    path = settings.artifact_root / "runs" / run["id"] / "preprocessor.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    response = client.post(f"/api/v1/runs/{run['id']}/evaluate", json={}, headers=HEADERS)
    task = wait_for(client, response.json()["task_id"], "failed", "succeeded", timeout=60)
    assert task["state"] == "failed" and "not the one Classyra wrote" in task["error"]["detail"]

    assert client.delete(f"/api/v1/experiments/{run['experiment_id']}", headers=HEADERS).status_code == 204
    assert not (settings.artifact_root / "runs" / run["id"]).exists()


@pytest.mark.parametrize("model", ["dl_textcnn", "dl_bilstm"])
def test_multilabel_text_runs(client, model):
    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    run = finish(client, start(client, deep(dataset, made, model, params={"max_length": 16},
                                            training={"monitor": "f1_micro"})))
    assert run["summary"]["task"] == "multilabel" and run["summary"]["outputs"] == 2
    assert value(run["metrics"]["val"], "f1_micro") > 0.8
    assert evaluate(client, run["id"])["test"]["samples"]


def colors(client):
    files = {}
    for label, color in (("red", (220, 10, 10)), ("blue", (10, 10, 220))):
        for i in range(20):
            files[f"{label}/{i}.png"] = image_bytes((color[0], i * 9, color[2]))
    return make(client, "image", {"d.zip": zip_bytes(files)}, "colors")


def test_image_run_with_augmentation(client):
    dataset = colors(client)
    made = split(client, dataset)
    steps = [{"id": "resize", "params": {"size": 32}}, {"id": "normalize", "params": {"method": "train"}},
             {"id": "augment", "enabled": True}]
    run = finish(client, start(client, deep(dataset, made, "dl_cnn", steps=steps,
                                            params={"base_channels": 8, "blocks": 2},
                                            training={"batch_size": 8, "epochs": 10})))
    assert value(run["metrics"]["val"], "accuracy") > 0.9
    assert run["files"] == ["checkpoint", "model"] and evaluate(client, run["id"])["test"]["samples"] == 8


def test_fashionpedia_category_and_attributes(client, settings):
    fashionpedia_inbox(settings.fashionpedia_inbox)
    import_id = client.post("/api/v1/imports", json={"modality": "fashionpedia"}, headers=HEADERS).json()["id"]
    from .fixtures import inspect, register

    inspect(client, import_id)
    dataset = register(client, import_id, "fp", task_type="multiclass", include_parts=True, include_crowd=True)
    steps = [{"id": "resize", "params": {"size": 32}}]
    for field in ("category", "attributes"):
        made = split(client, dataset, strategy="predefined", ratios=[0.6, 0.0, 0.4], field=field, name=field)
        run = finish(client, start(client, deep(
            dataset, made, "dl_cnn", steps=steps, params={"base_channels": 4, "blocks": 2},
            training={"epochs": 2, "batch_size": 4, "early_stopping": False})))
        mapping = run["summary"]["label_mapping"]
        assert all(c["external_id"] is not None for c in mapping)
        assert run["summary"]["task"] == ("multilabel" if field == "attributes" else run["summary"]["task"])
        assert evaluate(client, run["id"])["test"]["samples"]


def test_cancelling_leaves_no_model(client, settings):
    dataset = table(client, rows=400)
    made = split(client, dataset)
    started = start(client, deep(dataset, made, "dl_mlp", training={"epochs": 1000, "batch_size": 8,
                                                                    "early_stopping": False}))
    for _ in range(600):
        run = read(client, started["run_id"])
        if run["telemetry"]["epochs"]:
            break
        import time

        time.sleep(0.1)
    assert run["state"] == "running" and run["telemetry"]["epochs"]
    client.post(f"/api/v1/tasks/{started['task_id']}/cancel", headers=HEADERS)
    run = finish(client, started, state="cancelled")
    # no model, but the last finished epoch is kept so that the run can be resumed
    assert "checkpoint" in run["files"] and "model" not in run["files"] and run["artifact"] is None
    assert not list((settings.artifact_root / "runs" / run["id"]).glob("*.part"))


def test_failure_is_reported_with_a_trace_and_no_files(client, settings):
    dataset = table(client)
    made = split(client, dataset)
    started = start(client, deep(dataset, made, "dl_mlp", training={"learning_rate": 10, "optimizer": "sgd",
                                                                    "epochs": 200, "early_stopping": False}))
    run = wait_for(client, started["task_id"], "succeeded", "failed", timeout=120)
    detail = read(client, started["run_id"])
    if run["state"] == "failed":  # whether a huge rate diverges depends on the numbers; when it does, it must be clear
        assert detail["error"]["trace_id"] and "model" not in detail["files"]
    assert json.dumps(detail["telemetry"])  # never NaN in what the page reads


def test_a_cancelled_run_resumes_from_its_checkpoint(client, settings):
    import time

    dataset = table(client, rows=400)
    made = split(client, dataset)
    started = start(client, deep(dataset, made, "dl_mlp", training={"epochs": 60, "batch_size": 8,
                                                                    "early_stopping": False}))
    for _ in range(600):
        if read(client, started["run_id"])["telemetry"]["epochs"]:
            break
        time.sleep(0.05)
    client.post(f"/api/v1/tasks/{started['task_id']}/cancel", headers=HEADERS)
    first = finish(client, started, state="cancelled")
    plan = client.get(f"/api/v1/runs/{first['id']}/rerun").json()
    assert plan["resume"] == {"available": True, "possible": True, "reason": None}

    body = {"name": None, "accept_changes": bool(plan["changes"])}
    second = client.post(f"/api/v1/runs/{first['id']}/resume", json=body, headers=HEADERS)
    assert second.status_code == 202, second.text
    run = finish(client, second.json())
    history = run["metrics"]["history"]
    assert [row["epoch"] for row in history] == list(range(1, 61))
    assert run["metrics"]["training"]["resumed_after_epoch"] >= 1
    assert run["resume_from"] == run["parent_run_id"] == first["id"]
    assert run["files"] == ["checkpoint", "model", "preprocessor"] and evaluate(client, run["id"])["test"]["samples"]
    # repeating a resumed run trains from the start, and a finished run cannot be resumed
    assert client.get(f"/api/v1/runs/{run['id']}/rerun").json()["resume"]["available"] is False
    refused = client.post(f"/api/v1/runs/{run['id']}/resume", json=body, headers=HEADERS)
    assert refused.status_code == 409


def test_a_changed_checkpoint_is_not_resumed(client, settings):
    import time

    dataset = table(client, rows=400)
    made = split(client, dataset)
    started = start(client, deep(dataset, made, "dl_mlp", training={"epochs": 1000, "batch_size": 8,
                                                                    "early_stopping": False}))
    for _ in range(600):
        if read(client, started["run_id"])["telemetry"]["epochs"]:
            break
        time.sleep(0.05)
    client.post(f"/api/v1/tasks/{started['task_id']}/cancel", headers=HEADERS)
    run = finish(client, started, state="cancelled")
    path = settings.artifact_root / "runs" / run["id"] / "last.pt"
    path.write_bytes(path.read_bytes() + b"x")
    again = client.post(f"/api/v1/runs/{run['id']}/resume", json={"name": None, "accept_changes": True},
                        headers=HEADERS)
    failed = finish(client, again.json(), state="failed")
    assert "not the one Classyra wrote" in failed["error"]["detail"] and failed["files"] == []


def test_a_checkpoint_recorded_but_not_yet_renamed_is_still_found(tmp_path):
    """A worker killed between recording a checkpoint and renaming it leaves the bytes in the .part file."""
    from classyra.dl import checkpoint
    from classyra.ml import artifacts

    content = {"format": checkpoint.FORMAT} | dict.fromkeys(checkpoint.STATE, 1)
    torch.save(content, tmp_path / "last.pt.part")
    digest = artifacts.sha256(tmp_path / "last.pt.part")
    torch.save(content | {"epoch": 0}, tmp_path / "last.pt")  # the previous epoch is still under the final name
    assert checkpoint.resumable(tmp_path, "last.pt", digest)["epoch"] == 1
