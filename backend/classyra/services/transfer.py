"""Moving experiment records between Classyra installations.

The archive holds records, logs, the split and the stored predictions. It deliberately holds no dataset files
and no model files: loading a model can mean unpickling it, which would let an archive from someone else run
code. An imported run can therefore be read, compared, reported and trained again, but not used to predict.

Importing needs the same dataset (by content fingerprint) to be in this installation already. Nothing from the
archive is ever used as a file path.
"""

import hashlib
import io
import json
import re
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from classyra import __version__
from classyra.db import models
from classyra.db.base import utcnow
from classyra.dl import registry as architectures
from classyra.errors import AppError
from classyra.ml import registry, store
from classyra.services import tracking, training
from classyra.services.frames import Data
from classyra.services.splits import PARTS

FORMAT, VERSION = "classyra.experiment", 1
MAX_ARCHIVE = 200 * 1024**2
MAX_RECORDS = 50 * 1024**2
MAX_ARRAYS = 500 * 1024**2
MAX_RUNS = 500
RUN_ID = r"^[0-9a-f-]{36}$"
ENDED = ("succeeded", "failed", "cancelled", "interrupted")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DatasetRef(_Strict):
    name: str = Field(max_length=500)
    modality: str = Field(max_length=40)
    fingerprint: str = Field(min_length=16, max_length=200)


class _Split(_Strict):
    name: str = Field(max_length=500)
    config: dict
    summary: dict
    fingerprint: str = Field(min_length=16, max_length=200)
    parts: str = Field(pattern=r"^[012]+$")
    folds: list[int] | None


class _Experiment(_Strict):
    name: str = Field(min_length=1, max_length=500)
    question: str | None = Field(max_length=4000)
    task: dict | None
    intent: dict | None


class _Log(_Strict):
    at: datetime
    message: str = Field(max_length=20_000)


class _Run(_Strict):
    id: str = Field(pattern=RUN_ID)
    number: int = Field(ge=1)
    parent_run_id: str | None
    state: Literal[ENDED]
    name: str | None = Field(max_length=200)
    notes: str | None = Field(max_length=4000)
    baseline: bool
    config: dict
    seed: int | None
    model_key: str
    model_version: str | None
    summary: dict | None
    warnings: list | None
    environment: dict | None
    metrics: dict | None
    test: dict | None
    test_evaluation_count: int = Field(ge=0)
    error: dict | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    logs: list[_Log]


class _Archive(_Strict):
    format: Literal["classyra.experiment"]
    version: Literal[1]
    classyra_version: str = Field(max_length=40)
    exported_at: datetime
    dataset: _DatasetRef
    experiment: _Experiment
    split: _Split
    runs: list[_Run] = Field(min_length=1, max_length=MAX_RUNS)


def _refuse(detail: str) -> AppError:
    return AppError(422, "invalid_archive", detail)


# ---- export ----

def export(session: Session, root: Path, experiment_id: str) -> tuple[str, bytes]:
    experiment = session.get(models.Experiment, experiment_id)
    if experiment is None:
        raise AppError(404, "experiment_not_found", "No experiment has this ID.")
    split = session.get(models.SplitSet, experiment.split_set_id) if experiment.split_set_id else None
    if split is None:
        raise AppError(409, "no_split", "This experiment's split no longer exists, so it cannot be exported.")
    version = session.get(models.DatasetVersion, experiment.version_id)
    dataset = session.get(models.Dataset, version.dataset_id)
    a = models.SplitAssignment
    rows = session.execute(select(models.Sample.id, a.part, a.fold).join(a, a.sample_id == models.Sample.id)
                           .where(a.split_set_id == split.id).order_by(models.Sample.index)).all()
    position = {sample_id: i for i, (sample_id, _, _) in enumerate(rows)}
    folds = [-1 if fold is None else fold for _, _, fold in rows]

    runs, arrays = [], {}
    query = select(models.ExperimentRun).where(models.ExperimentRun.experiment_id == experiment.id)
    for run in session.scalars(query.order_by(models.ExperimentRun.number)):
        task = session.get(models.Task, run.task_id) if run.task_id else None
        state, error = training.state_of(run, task)
        if state not in ENDED:
            continue
        logs = [{"at": i["at"].isoformat(), "message": i["message"][:20_000]} for i in tracking.logs_of(session, run)]
        imported = (run.provenance_json or {}).get("imported") or {}
        logs = logs or imported.get("logs", [])
        runs.append({
            "id": run.id, "number": run.number, "parent_run_id": run.parent_run_id, "state": state, "name": run.name,
            "notes": run.notes, "baseline": run.is_baseline, "config": run.config_json, "seed": run.seed,
            "model_key": run.model_key, "model_version": run.model_version, "summary": run.summary_json,
            "warnings": run.warnings_json, "environment": run.env_json, "metrics": run.metrics_json,
            "test": run.test_json, "test_evaluation_count": run.test_evaluation_count, "error": error,
            "started_at": run.started_at and run.started_at.isoformat(),
            "finished_at": run.finished_at and run.finished_at.isoformat(),
            "created_at": run.created_at.isoformat(), "logs": logs,
        })
        for part in ("val", "test"):
            stored = store.load(session, root, run.id, part) if state == "succeeded" else None
            if stored is None:
                continue
            content = {"positions": np.array([position[int(i)] for i in stored["ids"]], dtype=np.int64),
                       "truth": stored["truth"], "predicted": stored["predicted"],
                       "probabilities": np.asarray(stored["probabilities"])}
            if stored["scores"] is not None:
                content["scores"] = stored["scores"].astype(np.float32)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **content)
            arrays[f"predictions/{run.id}-{part}.npz"] = buffer.getvalue()
    if not runs:
        raise AppError(409, "nothing_to_export", "This experiment has no finished run yet.")

    records = {
        "format": FORMAT, "version": VERSION, "classyra_version": __version__, "exported_at": utcnow().isoformat(),
        "dataset": {"name": dataset.name, "modality": dataset.modality, "fingerprint": version.fingerprint},
        "experiment": {"name": experiment.name, "question": experiment.question, "task": experiment.task_json,
                       "intent": experiment.intent_json},
        "split": {"name": split.name, "config": split.config_json, "summary": split.summary_json,
                  "fingerprint": split.fingerprint, "parts": "".join(str(PARTS.index(p)) for _, p, _ in rows),
                  "folds": folds if any(f >= 0 for f in folds) else None},
        "runs": runs,
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("experiment.json", json.dumps(records))
        for name, data in arrays.items():
            archive.writestr(name, data)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", experiment.name).strip("-")[:60] or "experiment"
    return f"classyra-{slug}.zip", out.getvalue()


# ---- import ----

def _member(archive: zipfile.ZipFile, name: str, limit: int) -> bytes | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        return None
    if info.file_size > limit:
        raise _refuse(f"“{name}” in the archive is too large.")
    with archive.open(info) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise _refuse(f"“{name}” in the archive is too large.")
    return data


def _no_constant(value: str):
    raise ValueError(f"{value} is not allowed")


def _records(archive: zipfile.ZipFile) -> _Archive:
    text = _member(archive, "experiment.json", MAX_RECORDS)
    if text is None:
        raise _refuse("This is not a Classyra experiment archive (experiment.json is missing).")
    try:
        return _Archive.model_validate(json.loads(text, parse_constant=_no_constant))
    except ValidationError as error:
        first = error.errors()[0]
        place = ".".join(str(p) for p in first["loc"])
        raise _refuse(f"The archive's records are not valid ({place}: {first['msg']}).") from None
    except (ValueError, RecursionError) as error:
        raise _refuse(f"experiment.json cannot be read: {error}") from None


def _check_run(run: _Run) -> None:
    if run.model_key not in registry.MODELS and run.model_key not in architectures.MODELS:
        raise _refuse(f"Run {run.number} used the model “{run.model_key}”, which this Classyra does not have.")
    if run.state != "succeeded":
        return
    summary, metrics = run.summary or {}, run.metrics or {}
    report = metrics.get("val") or metrics.get("train")
    classes = report.get("classes") if isinstance(report, dict) else None
    if (summary.get("task") not in ("binary", "multiclass", "multilabel") or not isinstance(summary.get("target"), str)
            or not isinstance(classes, list) or not all(isinstance(c, str) for c in classes) or len(classes) < 2):
        raise _refuse(f"The record of run {run.number} is incomplete.")


def _predictions(data: bytes, rows: int, classes: int, multilabel: bool) -> dict:
    wrong = _refuse("Stored predictions in the archive do not match the dataset.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as inner:
            if sum(i.file_size for i in inner.infolist()) > MAX_ARRAYS:
                raise _refuse("Stored predictions in the archive are too large.")
        with np.load(io.BytesIO(data), allow_pickle=False) as content:
            found = {key: content[key] for key in content.files}
        positions, truth, predicted = found["positions"], found["truth"], found["predicted"]
        scores, probabilities = found.get("scores"), bool(found["probabilities"])
    except (KeyError, ValueError, OSError, zipfile.BadZipFile):
        raise wrong from None
    shape = (len(positions), classes) if multilabel else (len(positions),)
    if (positions.ndim != 1 or positions.dtype.kind not in "iu" or len(np.unique(positions)) != len(positions)
            or (len(positions) and not (0 <= positions.min() and positions.max() < rows))):
        raise wrong
    for array in (truth, predicted):
        if array.shape != shape or array.dtype.kind not in "iub":
            raise wrong
        if array.size and not (0 <= array.min() and array.max() < (2 if multilabel else classes)):
            raise wrong
    if scores is not None and (scores.shape != (len(positions), classes) or scores.dtype.kind != "f"):
        raise wrong
    return {"positions": positions, "truth": truth, "predicted": predicted, "scores": scores,
            "probabilities": probabilities}


def _local_version(session: Session, wanted: _DatasetRef) -> models.DatasetVersion:
    query = select(models.DatasetVersion).where(models.DatasetVersion.fingerprint == wanted.fingerprint)
    for version in session.scalars(query.order_by(models.DatasetVersion.created_at.desc())):
        if version.state != "files_removed" and Path(version.storage_path or "").is_dir():
            return version
    raise AppError(409, "dataset_missing",
                   f"Import the dataset “{wanted.name}” first, from the same files and with the same options. "
                   "Experiment archives do not contain data, and no dataset here matches this one.")


def _split_for(session: Session, data: Data, wanted: _Split) -> models.SplitSet:
    if len(wanted.parts) != len(data) or (wanted.folds is not None and len(wanted.folds) != len(data)):
        raise _refuse("The split in the archive does not fit the dataset.")
    parts = np.frombuffer(wanted.parts.encode(), dtype=np.uint8).astype(np.int64) - ord("0")
    folds = np.array(wanted.folds if wanted.folds is not None else [-1] * len(data), dtype=np.int64)
    digest = hashlib.sha256(json.dumps([data.version.fingerprint, wanted.config], sort_keys=True).encode()
                            + parts.tobytes() + folds.tobytes()).hexdigest()
    if digest != wanted.fingerprint:
        raise _refuse("The split in the archive was changed: it does not match its own fingerprint.")
    found = session.scalar(select(models.SplitSet).where(models.SplitSet.version_id == data.version.id,
                                                         models.SplitSet.fingerprint == digest))
    if found:
        return found
    split = models.SplitSet(version_id=data.version.id, name=wanted.name, config_json=wanted.config,
                            summary_json=wanted.summary, fingerprint=digest)
    session.add(split)
    session.flush()
    ids = data.samples["id"].tolist()
    for start in range(0, len(ids), 5000):
        session.execute(insert(models.SplitAssignment), [
            {"split_set_id": split.id, "sample_id": ids[i], "part": PARTS[parts[i]],
             "fold": None if folds[i] < 0 else int(folds[i])}
            for i in range(start, min(start + 5000, len(ids)))])
    return split


def _already_here(session: Session, records: _Archive) -> bool:
    """Every run of the archive is in this installation, as the original or as an earlier import."""
    have = set()
    fingerprint = records.split.fingerprint
    query = select(models.ExperimentRun).where(models.ExperimentRun.split_fingerprint == fingerprint)
    for run in session.scalars(query):
        have.add(run.id)
        have.add(((run.provenance_json or {}).get("imported") or {}).get("source_run_id"))
    return all(run.id in have for run in records.runs)


def load(session: Session, root: Path, content: bytes, written: list[Path]) -> dict:
    """Adds the archive as a new experiment. Folders created are listed in `written`, so that the caller can
    remove them if the transaction does not commit."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise _refuse("This file is not a ZIP archive.") from None
    with archive:
        records = _records(archive)
        for run in records.runs:
            _check_run(run)
        if len({r.id for r in records.runs}) != len(records.runs):
            raise _refuse("The archive lists a run twice.")
        version = _local_version(session, records.dataset)
        data = Data(session, version.dataset_id)
        if data.version.id != version.id:
            raise AppError(409, "dataset_missing", "The matching dataset version is not the current one.")
        if _already_here(session, records):
            raise AppError(409, "already_imported", "Every run in this archive is already in this Classyra.")
        split = _split_for(session, data, records.split)

        name = records.experiment.name
        taken = select(models.Experiment.id).where(models.Experiment.split_set_id == split.id,
                                                   models.Experiment.name == name)
        if session.scalar(taken):
            name = f"{name} (imported {utcnow():%Y-%m-%d %H:%M:%S})"
        experiment = models.Experiment(
            name=name, question=records.experiment.question, version_id=version.id, split_set_id=split.id,
            task_json=records.experiment.task, intent_json=records.experiment.intent)
        session.add(experiment)
        session.flush()

        ids = {run.id: str(uuid.uuid4()) for run in records.runs}
        sample_ids = data.samples["id"].to_numpy()
        for number, record in enumerate(sorted(records.runs, key=lambda r: r.number), 1):
            run_id = ids[record.id]
            config = {k: v for k, v in record.config.items() if k not in ("resume_from", "parent_run_id")}
            config |= {"dataset_id": version.dataset_id, "split_id": split.id, "experiment_id": experiment.id}
            if record.config.get("resume_from") in ids:
                config["resume_from"] = ids[record.config["resume_from"]]
            snapshot = tracking.snapshot(session, data.dataset, data.version, split,
                                         training.model_name(record.model_key))
            run = models.ExperimentRun(
                id=run_id, experiment_id=experiment.id, number=number, state=record.state, name=record.name,
                notes=record.notes, is_baseline=False, config_json=config, seed=record.seed,
                model_key=record.model_key, model_version=record.model_version,
                dataset_fingerprint=version.fingerprint, split_fingerprint=split.fingerprint,
                summary_json=record.summary, warnings_json=record.warnings, env_json=record.environment,
                metrics_json=record.metrics, test_json=record.test,
                test_evaluation_count=record.test_evaluation_count, error_json=record.error,
                started_at=record.started_at, finished_at=record.finished_at, created_at=record.created_at,
                provenance_json=snapshot | {"files": tracking.data_files(version), "imported": {
                    "source_run_id": record.id, "imported_at": utcnow().isoformat(),
                    "source_dataset": records.dataset.name, "classyra_version": records.classyra_version,
                    "logs": [{"at": e.at.isoformat(), "message": e.message} for e in record.logs]}})
            session.add(run)
            session.flush()

            folder = root / "runs" / run_id
            folder.mkdir(parents=True, exist_ok=True)
            written.append(folder)
            lines = "".join(f"{e.at.isoformat()}  {e.message.replace(chr(10), ' ')}\n" for e in record.logs)
            tracking.register(session, run_id, "log", root, tracking.write(folder / "log.txt", lines))
            if record.state != "succeeded":
                continue
            summary = record.summary
            classes = (record.metrics.get("val") or record.metrics.get("train"))["classes"]
            for part in ("val", "test"):
                stored = _member(archive, f"predictions/{record.id}-{part}.npz", MAX_ARRAYS)
                if stored is None:
                    continue
                found = _predictions(stored, len(data), len(classes), summary["task"] == "multilabel")
                store.save(session, root, run_id, part, sample_ids[found["positions"]], found["truth"],
                           found["predicted"], found["scores"], found["probabilities"])
            try:
                tracking.write_charts(session, root, run)
            except (KeyError, TypeError, ValueError, AttributeError):
                raise _refuse(f"The figures of run {record.number} cannot be read.") from None
        for record in records.runs:
            if record.parent_run_id in ids:
                session.get(models.ExperimentRun, ids[record.id]).parent_run_id = ids[record.parent_run_id]
    return {"experiment_id": experiment.id, "name": name, "runs": len(records.runs)}
