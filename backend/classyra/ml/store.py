"""Per-row results of scoring one part, kept so that curves and errors come from the real run.

The file is a plain NumPy archive read with pickling turned off, so loading it cannot run code.
"""

from pathlib import Path

import numpy as np

from classyra.db import models
from classyra.errors import AppError
from classyra.ml import artifacts


def kind(part: str) -> str:
    return f"predictions_{part}"


def save(session, root: Path, run_id: str, part: str, ids, truth, predicted, scores, probabilities: bool) -> None:
    folder = root / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{kind(part)}.npz"
    partial = folder / f"{kind(part)}.part.npz"
    content = {"ids": np.asarray(ids, dtype=np.int64), "truth": np.asarray(truth), "predicted": np.asarray(predicted),
               "probabilities": np.asarray(bool(probabilities))}
    if scores is not None:
        content["scores"] = np.asarray(scores, dtype=np.float32)
    np.savez_compressed(partial, **content)
    partial.replace(path)
    record = find(session, run_id, part)
    if record is None:
        record = models.ArtifactReference(owner_type="run", owner_id=run_id, kind=kind(part),
                                          media_type="application/octet-stream")
        session.add(record)
    record.rel_path = path.relative_to(root).as_posix()
    record.sha256, record.size_bytes = artifacts.sha256(path), path.stat().st_size


def find(session, run_id: str, part: str):
    from sqlalchemy import select

    a = models.ArtifactReference
    return session.scalar(select(a).where(a.owner_type == "run", a.owner_id == run_id, a.kind == kind(part)))


def load(session, root: Path, run_id: str, part: str) -> dict | None:
    record = find(session, run_id, part)
    if record is None:
        return None
    path = (root / record.rel_path).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise AppError(409, "artifact_missing", "The stored predictions of this run are missing.")
    if artifacts.sha256(path) != record.sha256:
        raise AppError(409, "artifact_changed", "The stored predictions are not the ones Classyra wrote.")
    with np.load(path, allow_pickle=False) as content:
        return {"ids": content["ids"], "truth": content["truth"], "predicted": content["predicted"],
                "scores": content["scores"].astype(float) if "scores" in content else None,
                "probabilities": bool(content["probabilities"])}
