"""Saved models. A file is only unpickled after its SHA-256 matches what Classyra recorded when writing it."""

import hashlib
from pathlib import Path

import joblib

from classyra.errors import AppError


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(bundle: dict, root: Path, run_id: str) -> tuple[str, str, int]:
    """Writes atomically; returns (path relative to the artifact root, sha256, size)."""
    folder = root / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "model.joblib.part"
    joblib.dump(bundle, partial, compress=3)
    path = folder / "model.joblib"
    partial.replace(path)
    return path.relative_to(root).as_posix(), sha256(path), path.stat().st_size


def load(root: Path, rel_path: str, expected: str) -> dict:
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise AppError(409, "artifact_missing", "The saved model file is missing.")
    if sha256(path) != expected:
        raise AppError(409, "artifact_changed",
                       "The saved model file is not the one Classyra wrote, so it will not be loaded.")
    return joblib.load(path)
