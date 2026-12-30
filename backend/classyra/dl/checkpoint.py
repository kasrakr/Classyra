"""Saved deep models.

Weights are read with `torch.load(weights_only=True)`, which cannot run code. The fitted table transformer is
a joblib file and is opened only when its SHA-256 matches what Classyra recorded when it wrote it. Both live
under the artifact folder; there is no way to load a path chosen by a user.
"""

from pathlib import Path

import torch

from classyra.dl import data, registry, trainer
from classyra.errors import AppError
from classyra.ml import artifacts

FORMAT = 1


def verified(root: Path, rel_path: str, expected: str) -> Path:
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise AppError(409, "artifact_missing", "The saved model file is missing.")
    if artifacts.sha256(path) != expected:
        raise AppError(409, "artifact_changed",
                       "The saved model file is not the one Classyra wrote, so it will not be loaded.")
    return path


STATE = ("epoch", "model", "optimizer", "scheduler", "scaler", "history", "best", "best_epoch", "waited", "rng")


def resumable(root: Path, rel_path: str, expected: str) -> dict:
    """A checkpoint of an unfinished run. If the worker was killed between recording a file and renaming it
    into place, the recorded contents are still in the ".part" file."""
    failure = None
    for candidate in (rel_path, rel_path + ".part"):
        try:
            path = verified(root, candidate, expected)
        except AppError as error:
            failure = failure or error  # what is wrong with the file itself, not with the spare
            continue
        content = torch.load(path, map_location="cpu", weights_only=True)
        if content.get("format") != FORMAT or "rng" not in content:
            raise AppError(409, "artifact_format", "This checkpoint cannot be resumed by this version.")
        return {key: content[key] for key in STATE}
    raise failure


def resume_states(root: Path, last: tuple[str, str], best: tuple[str, str] | None) -> tuple[dict, dict]:
    """(the newest epoch, the best epoch so far) of an unfinished run."""
    newest = resumable(root, *last)
    if newest["best_epoch"] == newest["epoch"]:
        return newest, newest
    kept = resumable(root, *best) if best else None
    if kept is None or kept["epoch"] != newest["best_epoch"]:
        raise AppError(409, "artifact_changed", "The best-epoch checkpoint does not belong to the last one.")
    return newest, kept


class Predictor:
    """A trained network with the preprocessing it was trained with."""

    def __init__(self, content: dict, transformer=None, device: str = "cpu"):
        if content.get("format") != FORMAT:
            raise AppError(409, "artifact_format", "This checkpoint has a format this version cannot read.")
        architecture = registry.require(content["model_key"])
        if architecture.version != content["model_version"]:
            raise AppError(409, "artifact_format", "The architecture changed since this model was saved.")
        self.content, self.task, self.classes = content, content["task"], content["classes"]
        self.state = dict(content["preprocessing"])
        if transformer is not None:
            self.state["transformer"] = transformer
        params = dict(content["params"])
        if "pretrained" in params:
            params["pretrained"] = False  # the saved weights replace any starting weights
        self.model = architecture.build(params, data.shape(self.state), content["outputs"])
        self.model.load_state_dict(content["model"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def logits(self, dataset, batch_size: int = 64, stop=lambda: None) -> torch.Tensor:
        return trainer.predict(self.model, dataset, batch_size, self.device, stop)


def load(root: Path, model: tuple[str, str], preprocessor: tuple[str, str] | None = None,
         device: str = "cpu") -> Predictor:
    """`model` and `preprocessor` are (relative path, sha256) pairs from the artifact records."""
    content = torch.load(verified(root, *model), map_location="cpu", weights_only=True)
    transformer = None
    if preprocessor is not None:
        transformer = artifacts.load(root, *preprocessor)["transformer"]
    return Predictor(content, transformer, device)
