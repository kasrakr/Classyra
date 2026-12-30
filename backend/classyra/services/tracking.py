"""What is recorded about a run beyond its metrics, and the files that belong to it.

SQLite holds the records; logs, charts, models, predictions and reports are files. A file is only offered
after it has been found on disk, and only served after its SHA-256 matches what was recorded.
"""

import hashlib
import json
import logging
import os
import platform
import sys
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from classyra.db import models
from classyra.errors import AppError
from classyra.ml import artifacts

log = logging.getLogger("classyra.tracking")
REPORT_KINDS = ("report_html", "report_pdf")
MEDIA = {".json": "application/json", ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml",
         ".html": "text/html; charset=utf-8", ".pdf": "application/pdf"}


# ---- what the computer is and used ----

def hardware() -> dict:
    return {"machine": platform.machine(), "processor": platform.processor() or None,
            "total_memory_bytes": _total_memory()}


def _total_memory() -> int | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            *[(f"other{i}", ctypes.c_ulonglong) for i in range(6)]]

            status = Status(length=ctypes.sizeof(Status))
            return int(status.total) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None


def peak_memory() -> int | None:
    """Peak resident memory of this process. Each task has its own worker, so this is the run's."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", ctypes.c_size_t),
                            *[(f"other{i}", ctypes.c_size_t) for i in range(7)]]

            kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            counters = Counters(cb=ctypes.sizeof(Counters))
            ok = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            return int(counters.peak) if ok else None
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (OSError, ValueError, AttributeError, ImportError):
        return None


# ---- provenance ----

def data_files(version: models.DatasetVersion) -> dict:
    """A cheap identity of the files behind a dataset version, to notice later that they changed."""
    folder = Path(version.storage_path or "")
    table = folder / "data.parquet"
    if table.is_file():
        return {"table_sha256": artifacts.sha256(table)}
    count = size = 0
    images = folder / "images"
    if images.is_dir():
        for path in images.rglob("*"):
            if path.is_file():
                count, size = count + 1, size + path.stat().st_size
        return {"image_files": count, "image_bytes": size}
    return {}


def _part_identity(session: Session, split_id: str) -> dict:
    a = models.SplitAssignment
    parts: dict[str, list[int]] = {}
    for part, sample_id in session.execute(select(a.part, a.sample_id).where(a.split_set_id == split_id)):
        parts.setdefault(part, []).append(sample_id)
    return {part: {"rows": len(ids),
                   "identity": hashlib.sha256(np.sort(np.array(ids, dtype="<i8")).tobytes()).hexdigest()[:16]}
            for part, ids in sorted(parts.items())}


def provenance(session: Session, data, split: models.SplitSet, model) -> dict:
    return snapshot(session, data.dataset, data.version, split, model.name) | {"files": data_files(data.version)}


def snapshot(session, dataset, version, split, model_name) -> dict:
    return {
        "dataset": {"id": dataset.id, "name": dataset.name, "modality": dataset.modality, "source": dataset.source,
                    "version": version.number, "fingerprint": version.fingerprint,
                    "license_note": version.license_note},
        "split": None if split is None else {
            "id": split.id, "name": split.name, "fingerprint": split.fingerprint,
            "strategy": split.config_json.get("strategy"), "ratios": split.config_json.get("ratios"),
            "seed": split.config_json.get("seed"), "group_column": split.config_json.get("group_column"),
            "parts": _part_identity(session, split.id)},
        "model_name": model_name,
    }


def provenance_of(session: Session, run: models.ExperimentRun) -> dict:
    """The stored snapshot, or for runs from before phase 7 what can still be looked up, marked as such."""
    if run.provenance_json:
        shown = run.provenance_json | {"recorded_at_training": "imported" not in run.provenance_json}
        if "imported" in shown:  # the log is shown with the run, not twice
            shown["imported"] = {k: v for k, v in shown["imported"].items() if k != "logs"}
        return shown
    from classyra.services import training

    experiment = session.get(models.Experiment, run.experiment_id)
    version = session.get(models.DatasetVersion, experiment.version_id)
    split = session.get(models.SplitSet, experiment.split_set_id) if experiment.split_set_id else None
    found = snapshot(session, session.get(models.Dataset, version.dataset_id), version, split,
                      training.model_name(run.model_key))
    return found | {"files": {}, "recorded_at_training": False}


def duration(run: models.ExperimentRun, task: models.Task | None) -> float | None:
    end = run.finished_at or (task.finished_at if task else None)
    if run.started_at is None or end is None:
        return None
    return round(max((end - run.started_at).total_seconds(), 0.0), 3)


# ---- artifacts ----

def register(session: Session, owner: str, kind: str, root: Path, path: Path) -> models.ArtifactReference:
    a = models.ArtifactReference
    rel = path.relative_to(root).as_posix()
    record = session.scalar(select(a).where(a.owner_type == "run", a.owner_id == owner, a.kind == kind,
                                            a.rel_path == rel))
    if record is None:
        record = a(owner_type="run", owner_id=owner, kind=kind, rel_path=rel,
                   media_type=MEDIA.get(path.suffix, "application/octet-stream"))
        session.add(record)
    record.sha256, record.size_bytes = artifacts.sha256(path), path.stat().st_size
    return record


def write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
    partial.replace(path)
    return path


def logs_of(session: Session, run: models.ExperimentRun) -> list[dict]:
    e = models.TaskEvent
    ids = [t for t in (run.task_id, run.evaluation_task_id) if t]
    rows = session.scalars(select(e).where(e.task_id.in_(ids), e.type == "log").order_by(e.created_at, e.seq))
    return [{"at": r.created_at, "message": r.data_json["message"]} for r in rows]


def write_log(session: Session, root: Path, run: models.ExperimentRun) -> None:
    lines = "".join(f"{item['at'].isoformat()}  {item['message']}\n" for item in logs_of(session, run))
    register(session, run.id, "log", root, write(root / "runs" / run.id / "log.txt", lines))


def write_charts(session: Session, root: Path, run: models.ExperimentRun) -> None:
    from classyra.services import charts

    specs = charts.build(run.metrics_json, run.test_json)
    if not specs:
        return
    folder = root / "runs" / run.id / "charts"
    register(session, run.id, "chart_data", root, write(folder / "charts.json", json.dumps(specs, indent=1)))
    for spec in specs:
        register(session, run.id, f"chart_{spec['id']}", root, write(folder / f"{spec['id']}.svg", charts.svg(spec)))


def finalize(sessions, root: Path, run_id: str) -> None:
    """Writes the log and chart files. A problem here is logged and never changes the run's outcome."""
    for step in (write_log, write_charts):
        try:
            with sessions.begin() as session:
                step(session, root, session.get(models.ExperimentRun, run_id))
        except Exception:
            log.exception("could not write run files", extra={"run_id": run_id})


def resolve(root: Path, rel_path: str) -> Path | None:
    path = (root / rel_path).resolve()
    return path if path.is_relative_to(root.resolve()) and path.is_file() else None


def listing(session: Session, settings, run_id: str) -> list[dict]:
    a = models.ArtifactReference
    rows = session.scalars(select(a).where(a.owner_type == "run", a.owner_id == run_id)
                           .order_by(a.kind, a.created_at))
    result = []
    for record in rows:
        root = settings.report_root if record.kind in REPORT_KINDS else settings.artifact_root
        path = resolve(root, record.rel_path)
        status = "missing" if path is None else "ok" if path.stat().st_size == record.size_bytes else "changed"
        result.append({"id": record.id, "kind": record.kind, "name": Path(record.rel_path).name,
                       "size_bytes": record.size_bytes, "sha256": record.sha256, "status": status,
                       "created_at": record.created_at})
    return result


def open_artifact(session: Session, settings, run_id: str, artifact_id: str) -> tuple[Path, models.ArtifactReference]:
    record = session.get(models.ArtifactReference, artifact_id)
    if record is None or record.owner_id != run_id:
        raise AppError(404, "artifact_not_found", "This run has no such file.")
    root = settings.report_root if record.kind in REPORT_KINDS else settings.artifact_root
    path = resolve(root, record.rel_path)
    if path is None:
        raise AppError(409, "artifact_missing", "The file is no longer on disk.")
    if artifacts.sha256(path) != record.sha256:
        raise AppError(409, "artifact_changed", "The file is not the one Classyra wrote, so it is not served.")
    return path, record
