"""The searchable run ledger. A local library holds hundreds of runs, not millions, so it filters in Python."""

from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from classyra.db import models
from classyra.services import tracking, training

SORTS = ("created_at", "duration_seconds", "model_name", "dataset", "state", "metric")


def rows(session: Session, part: str, metric: str) -> list[dict]:
    experiments = {e.id: e for e in session.scalars(select(models.Experiment))}
    tasks = {t.id: t for t in session.scalars(
        select(models.Task).where(models.Task.id.in_(select(models.ExperimentRun.task_id))))}
    versions = {v.id: v for v in session.scalars(select(models.DatasetVersion))}
    datasets = {d.id: d for d in session.scalars(select(models.Dataset))}
    result = []
    for run in session.scalars(select(models.ExperimentRun)):
        experiment = experiments[run.experiment_id]
        task = tasks.get(run.task_id)
        state, error = training.state_of(run, task)
        dataset = datasets[versions[experiment.version_id].dataset_id]
        stored = (run.provenance_json or {}).get("dataset", {})
        report = run.test_json if part == "test" else (run.metrics_json or {}).get("val")
        value = next((m["value"] for m in (report or {}).get("metrics", []) if m["name"] == metric), None)
        result.append({
            "id": run.id, "number": run.number, "name": run.name, "notes": run.notes, "baseline": run.is_baseline,
            "experiment_id": experiment.id, "experiment_name": experiment.name, "state": state,
            "failure": (error or {}).get("detail") if state in ("failed", "interrupted") else None,
            "task_type": (experiment.task_json or {}).get("task_type"),
            "target": (experiment.task_json or {}).get("target"),
            "modality": stored.get("modality", dataset.modality), "dataset_id": dataset.id,
            "dataset": stored.get("name", dataset.name), "model_key": run.model_key,
            "model_name": training.model_name(run.model_key), "seed": run.seed, "parent_run_id": run.parent_run_id,
            "created_at": run.created_at, "duration_seconds": tracking.duration(run, task), "metric": value,
        })
    return result


def search(session: Session, *, text: str | None = None, state: str | None = None, task_type: str | None = None,
           modality: str | None = None, dataset_id: str | None = None, model_key: str | None = None,
           since: date | None = None, until: date | None = None, part: str = "val",
           metric: str = "balanced_accuracy", minimum: float | None = None, sort: str = "created_at",
           descending: bool = True, offset: int = 0, limit: int = 100) -> dict:
    every = rows(session, part, metric)
    wanted = {"state": state, "task_type": task_type, "modality": modality, "dataset_id": dataset_id,
              "model_key": model_key}
    words = (text or "").lower().split()

    def keep(row: dict) -> bool:
        if any(value and row[key] != value for key, value in wanted.items()):
            return False
        day = row["created_at"].date()  # UTC
        if (since and day < since) or (until and day > until):
            return False
        if minimum is not None and (row["metric"] is None or row["metric"] < minimum):
            return False
        haystack = " ".join(str(row[k] or "") for k in
                            ("name", "notes", "experiment_name", "dataset", "model_name", "target", "failure")).lower()
        return all(word in haystack for word in words)

    found = [r for r in every if keep(r)]
    present = sorted((r for r in found if r[sort] is not None), key=lambda r: (r[sort], r["created_at"]),
                     reverse=descending)
    found = present + [r for r in found if r[sort] is None]  # undefined values last, either way

    def options(key: str, name: str | None = None) -> list[dict]:
        pairs = {r[key]: r[name or key] for r in every if r[key]}
        return [{"value": v, "label": n} for v, n in sorted(pairs.items(), key=lambda p: str(p[1]))]

    return {"items": found[offset:offset + limit], "total": len(found), "all": len(every),
            "options": {"state": options("state"), "task_type": options("task_type"),
                        "modality": options("modality"), "dataset_id": options("dataset_id", "dataset"),
                        "model_key": options("model_key", "model_name")}}
