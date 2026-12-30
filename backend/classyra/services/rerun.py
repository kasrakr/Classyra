"""Repeating or resuming a saved run: what is still available, what has changed, and a new run that leaves the old
one alone."""

from pathlib import Path

from sqlalchemy.orm import Session

from classyra.db import models
from classyra.dl import registry as architectures
from classyra.errors import AppError
from classyra.ml import registry
from classyra.services import deep, tracking, training

NOT_CONFIG = ("experiment_id", "experiment_name", "run_name", "notes", "objective", "resume_from")
LABELS = {"python": "Python", "scikit_learn": "scikit-learn", "os": "Operating system", "cpu_count": "CPU count"}


def _plan(session: Session, settings, run_id: str) -> tuple[dict, dict | None]:
    run = training.require_run(session, run_id)
    experiment = session.get(models.Experiment, run.experiment_id)
    blockers, changes, notes = [], [], []
    old = run.env_json or {}

    model = architectures.MODELS.get(run.model_key) or registry.MODELS.get(run.model_key)
    if model is None:
        blockers.append(f"The model “{run.model_key}” is no longer implemented.")
    elif model.version != run.model_version:
        changes.append({"item": "Model implementation", "then": run.model_version, "now": model.version})

    version = session.get(models.DatasetVersion, experiment.version_id)
    stored = (run.provenance_json or {}).get("files") or {}
    if version is None or version.state == "files_removed" or not Path(version.storage_path or "").is_dir():
        blockers.append("The dataset's local files are gone.")
    elif version.fingerprint != run.dataset_fingerprint:
        blockers.append("The dataset fingerprint is not the one the run was trained on.")
    elif stored and tracking.data_files(version) != stored:
        blockers.append("The dataset's files on disk are different from what the run used.")
    elif not stored:
        notes.append("This run predates file checks, so the dataset files were not compared.")
    split = session.get(models.SplitSet, run.config_json.get("split_id"))
    if split is None or split.fingerprint != run.split_fingerprint:
        blockers.append("The saved split is missing or has changed.")

    config = {k: v for k, v in run.config_json.items() if k not in NOT_CONFIG}
    try:
        now = training.environment() | (deep.versions() if run.model_key in architectures.MODELS else {})
    except (ImportError, OSError) as error:
        blockers.append(f"A required library cannot be loaded: {error}")
        now = {}
    for key in sorted(set(old) & set(now)):
        if old[key] != now[key] and old[key] is not None:
            changes.append({"item": LABELS.get(key, key.replace("_", " ")), "then": old[key], "now": now[key]})
    if run.model_key in architectures.MODELS and old.get("device") == "cuda":
        from classyra.dl import trainer

        found = next((d for d in trainer.devices() if d["key"] == "cuda"), None)
        if found is None:
            changes.append({"item": "Device", "then": "cuda", "now": "cpu"})
            config["training"] = config["training"] | {"device": "cpu", "mixed_precision": False}
        elif found["name"] != old.get("device_name"):
            changes.append({"item": "Graphics card", "then": old.get("device_name"), "now": found["name"]})

    for item in tracking.listing(session, settings, run.id):
        if item["kind"] in ("model", "preprocessor", "checkpoint") and item["status"] != "ok":
            notes.append(f"The original {item['kind']} file is {item['status']}. A new run fits its own.")
    if not blockers:
        result = training.check(session, config)
        blockers += result["problems"]

    config |= {"experiment_id": experiment.id, "parent_run_id": run.id}
    note = ("The software and hardware records that exist match, but that does not guarantee identical numbers."
            if not changes else
            "The environment differs, so the new run may give different numbers. The old run is kept as it is.")
    return ({"possible": not blockers, "blockers": blockers, "changes": changes, "notes": notes, "statement": note},
            config)


def _resume(session: Session, settings, run_id: str, plan: dict) -> dict:
    """Whether an unfinished deep run can continue from its checkpoint."""
    run = training.require_run(session, run_id)
    state = training.state_of(run, session.get(models.Task, run.task_id) if run.task_id else None)[0]
    files = {a.kind: a for a in training.artifacts_of(session, run.id)}
    if state not in ("cancelled", "failed", "interrupted") or "checkpoint" not in files:
        return {"available": False, "possible": False, "reason": None}
    reason = None
    record = files["checkpoint"]
    if not any((settings.artifact_root / (record.rel_path + suffix)).is_file() for suffix in ("", ".part")):
        reason = "The checkpoint file is no longer on disk."
    elif not plan["possible"]:
        reason = " ".join(plan["blockers"])
    elif any(c["item"] == "Model implementation" for c in plan["changes"]):
        reason = "The architecture changed, so the saved weights no longer fit it. Start a new run instead."
    return {"available": True, "possible": reason is None, "reason": reason}


def check(session: Session, settings, run_id: str) -> dict:
    plan = _plan(session, settings, run_id)[0]
    return plan | {"resume": _resume(session, settings, run_id, plan)}


def create(session: Session, settings, run_id: str, name: str | None, notes: str | None,
           accept_changes: bool, resume: bool = False) -> dict:
    plan, config = _plan(session, settings, run_id)
    if resume:
        possible = _resume(session, settings, run_id, plan)
        if not possible["possible"]:
            raise AppError(409, "resume_blocked", possible["reason"] or
                           "Only a cancelled, failed or interrupted deep run with a checkpoint can be resumed.")
        config["resume_from"] = run_id
    if not plan["possible"]:
        raise AppError(409, "rerun_blocked", " ".join(plan["blockers"]))
    if plan["changes"] and not accept_changes:
        raise AppError(409, "rerun_changes_not_accepted", "The environment changed. Review the differences first.")
    run, task = training.create_run(session, config | {"run_name": name, "notes": notes}, settings.artifact_root)
    return {"run_id": run.id, "task_id": task.id}
