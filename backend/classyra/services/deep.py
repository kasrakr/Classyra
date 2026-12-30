"""The review step for deep-learning runs. torch is imported only when one is actually requested."""

import os
from importlib.metadata import version

from sqlalchemy import select
from sqlalchemy.orm import Session

from classyra.db import models
from classyra.errors import AppError
from classyra.ml.problem import refuse
from classyra.schemas.training import TrainingOptions
from classyra.services.frames import Data

MONITORS = {
    "single": ("val_loss", "balanced_accuracy", "f1_macro", "accuracy"),
    "multi": ("val_loss", "f1_micro", "f1_macro", "mean_average_precision"),
}


def versions() -> dict:
    return {"torch": version("torch"), "torchvision": version("torchvision")}


def label_mapping(found) -> list[dict]:
    """Output position -> class, with the dataset's own IDs, so a saved model can be read without the database."""
    field = found.data.field(found.field)
    rows = found.data.session.scalars(
        select(models.LabelClass).where(models.LabelClass.field_id == field.id).order_by(models.LabelClass.id))
    return [{"index": i, "name": c.name, "external_id": c.external_id, "supercategory": c.supercategory}
            for i, c in enumerate(rows)]


def prepare(session: Session, config: dict):
    """Returns (problem, training options, warnings) or raises with the reason."""
    from classyra.dl import models as networks
    from classyra.dl import problem, trainer

    if config.get("search") or config.get("cross_validate"):
        raise refuse("Parameter search and cross-validation are not available for deep-learning runs.")
    options = TrainingOptions(**(config.get("training") or {})).model_dump()
    options["seed"] = int(config.get("seed", 42))
    found = problem.DeepProblem(Data(session, config["dataset_id"]), config["split_id"], config)
    warnings = found.warnings
    allowed = MONITORS["multi" if found.multilabel else "single"]
    if len(found.rows["val"]):
        if options["monitor"] not in allowed:
            raise refuse(f"For this task the monitored value can be {', '.join(allowed)}.")
    else:
        if options["early_stopping"]:
            raise refuse("Early stopping needs a validation part. Turn it off or make a split with one.")
        warnings.append("There is no validation part, so the model of the last epoch is kept.")
    if options["device"] == "cuda" and not any(d["key"] == "cuda" for d in trainer.devices()):
        raise refuse("CUDA was requested but PyTorch finds no usable GPU on this computer.")
    options["device"] = trainer.resolve_device(options["device"]).type
    if options["mixed_precision"] and options["device"] != "cuda":
        options["mixed_precision"] = False
        warnings.append("Mixed precision applies to CUDA only, so it is off for this CPU run.")
    if found.model.pretrained and found.params["pretrained"]:
        path = networks.weights_file(found.model.pretrained)
        if not path.is_file():
            raise refuse(f"The pretrained weights are not on this computer. Classyra does not download them; put "
                         f"the file at {path} or turn pretrained weights off.")
        if found.steps and next(s for s in found.steps if s["id"] == "normalize")["params"]["method"] != "imagenet":
            warnings.append("Pretrained weights expect ImageNet normalization.")
    return found, options, warnings


def check(session: Session, config: dict) -> dict:
    try:
        import torch

        from classyra.dl import data, models as networks

        found, options, warnings = prepare(session, config)
        rows = found.training_positions(found.rows["train"])
        if found.modality == "image":
            state = {"size": found.size}
        else:
            state = data.fit(found, found.rows["train"])
        model = found.model.build(found.params, data.shape(state), found.outputs)
        _dry_run(torch, model, found, state)
        info = networks.describe(model)
    except AppError as error:
        if error.status == 404:
            raise
        return {"ok": False, "problems": [error.detail], "warnings": [], "summary": None}
    except (ValueError, RuntimeError) as error:
        return {"ok": False, "problems": [f"This configuration cannot be built: {error}"], "warnings": [],
                "summary": None}
    parts = {p: int(len(r)) for p, r in found.rows.items()}
    if not parts["test"]:
        warnings.append("This split has no test part, so the model cannot get a final evaluation.")
    if found.limited_from:
        warnings.append(f"Training uses a random {parts['train']:,} of {found.limited_from:,} rows.")
    size = data.shape(state)
    return {
        "ok": True, "problems": [], "warnings": warnings,
        "summary": {
            "engine": "deep", "modality": found.modality, "task": found.task, "target": found.field,
            "classes": len(found.classes), "parts": parts, "folds": 0, "model": found.model.name,
            "params": found.params, "training": options, "loss": found.model.losses[found.task],
            "outputs": found.outputs, "input": size, "device": options["device"],
            "parameters": info["parameters"], "trainable_parameters": info["trainable_parameters"],
            "layers": info["layers"], "steps_per_epoch": -(-len(rows) // options["batch_size"]),
            "cpu_count": os.cpu_count(), "imbalance": found.imbalance, "seed": found.seed,
        },
    }


def _dry_run(torch, model, found, state) -> None:
    """One forward pass on zeros, so that shape problems show up at review and not mid-run."""
    if found.modality == "tabular":
        inputs = torch.zeros(2, state["features"])
    elif found.modality == "text":
        inputs = torch.zeros(2, state["max_length"], dtype=torch.int64)
    else:
        if state["size"] ** 2 * 3 * 4 * 2 > 2 * 1024**3:
            raise refuse("This image size is too large.")
        inputs = torch.zeros(2, 3, state["size"], state["size"])
    model.eval()
    with torch.inference_mode():
        out = model(inputs)
    if tuple(out.shape) != (2, found.outputs):
        raise refuse(f"The architecture returned shape {tuple(out.shape)} instead of (batch, {found.outputs}).")
