"""Worker-side deep-learning training and test evaluation."""

import copy
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sqlalchemy import delete, select

from classyra.db import models
from classyra.db.base import utcnow
from classyra.errors import AppError
from classyra.ml import artifacts, store
from classyra.services import deep, tracking, training
from classyra.services.frames import Data

TRAIN_REPORT_ROWS = 2000


class _Stop:
    """Looks for a cancel request a few times a second, not on every batch."""

    def __init__(self, context):
        self.context, self.checked = context, 0.0

    def __call__(self):
        now = time.monotonic()
        if now - self.checked >= 0.3:
            self.checked = now
            self.context.check_cancelled()


def _measure(found, predictor_logits, dataset, positions) -> tuple[dict, dict, tuple]:
    from classyra.dl import trainer

    started = time.perf_counter()
    logits = predictor_logits(dataset)
    seconds = time.perf_counter() - started
    report = trainer.score(logits, found.task, found.y[positions], found.classes, found.positive)
    predicted, probabilities = trainer.outputs(logits, found.task, found.positive)
    ids = found.data.samples["id"].to_numpy()[positions]
    outputs = (ids, found.y[positions], predicted, probabilities, True)
    timing = {"samples": int(len(positions)), "seconds": round(seconds, 4),
              "ms_per_sample": round(1000 * seconds / max(len(positions), 1), 4)}
    return report, timing, outputs


def _record(run_id: str, root: Path, path: Path, kind: str) -> models.ArtifactReference:
    return models.ArtifactReference(
        owner_type="run", owner_id=run_id, kind=kind, rel_path=path.relative_to(root).as_posix(),
        sha256=artifacts.sha256(path), size_bytes=path.stat().st_size, media_type="application/octet-stream")


UNFINISHED = ("checkpoint", "best_checkpoint", "preprocessor")


def _keep(context, run_id: str, root: Path, path: Path, kind: str, current: Path | None = None) -> None:
    """Records a file of a run that is still training, so that the run can be resumed if it stops.
    `current` is where the bytes are now, when they have not been renamed to `path` yet."""
    current = current or path
    digest, size = artifacts.sha256(current), current.stat().st_size
    with context.sessions.begin() as session:
        record = session.scalar(select(models.ArtifactReference).where(
            models.ArtifactReference.owner_id == run_id, models.ArtifactReference.kind == kind))
        if record is None:
            session.add(models.ArtifactReference(
                owner_type="run", owner_id=run_id, kind=kind, rel_path=path.relative_to(root).as_posix(),
                sha256=digest, size_bytes=size, media_type="application/octet-stream"))
        else:
            record.sha256, record.size_bytes = digest, size


def _previous(session, root: Path, run_id: str) -> tuple[dict, dict]:
    from classyra.dl import checkpoint

    files = {a.kind: (a.rel_path, a.sha256) for a in training.artifacts_of(session, run_id)}
    if "checkpoint" not in files:
        raise AppError(409, "artifact_missing", "The run to resume has no saved checkpoint.")
    return checkpoint.resume_states(root, files["checkpoint"], files.get("best_checkpoint"))


def train(context, run_id: str, root: Path) -> None:
    import torch

    from classyra.dl import checkpoint, data, trainer
    from classyra.dl import models as networks

    with context.sessions() as session:
        run = session.get(models.ExperimentRun, run_id)
        config, fingerprint, split_fingerprint = run.config_json, run.dataset_fingerprint, run.split_fingerprint
        summary, env = run.summary_json, run.env_json
    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        run.state, run.started_at = "running", utcnow()
    context.progress("Preparing data")
    folder = root / "runs" / run_id
    stop = _Stop(context)

    with context.sessions() as session:
        found, options, _ = deep.prepare(session, config)
        previous = _previous(session, root, config["resume_from"]) if config.get("resume_from") else None
        if found.data.version.fingerprint != fingerprint or found.split.fingerprint != split_fingerprint:
            raise AppError(409, "data_changed", "The dataset or split changed after the run was registered.")
        flags = trainer.seed_everything(found.seed, options["deterministic"])
        device = trainer.resolve_device(options["device"])
        positions = found.training_positions(found.rows["train"], context.log)
        state = data.fit(found, np.unique(positions))
        model = found.model.build(found.params, data.shape(state), found.outputs)
        info = networks.describe(model)
        cache: dict = {}
        train_set = data.dataset(found, state, positions, cache, augment=True)
        val_rows = found.rows["val"]
        val_set = data.dataset(found, state, val_rows, cache) if len(val_rows) else None
        y_train = data.targets(found, positions)
        if found.task != "multiclass":
            y_train = y_train.float()
        loss_function, weights = trainer.loss_for(found.task, y_train, found.outputs,
                                                  found.imbalance == "class_weight")
        context.log(f"{found.model.name}: {found.task} classification of “{found.field}”, {len(positions):,} training "
                    f"rows, {info['parameters']:,} parameters, device {device.type}, seed {found.seed}.")

        folder.mkdir(parents=True, exist_ok=True)
        transformer = state.pop("transformer", None)
        preprocessor = None
        if transformer is not None:
            preprocessor = folder / "preprocessor.joblib"
            joblib.dump({"transformer": transformer}, preprocessor, compress=3)
            _keep(context, run_id, root, preprocessor, "preprocessor")
        header = {
            "format": checkpoint.FORMAT, "model_key": found.model.key, "model_version": found.model.version,
            "params": found.params, "task": found.task, "modality": found.modality, "classes": found.classes,
            "positive": found.positive, "outputs": found.outputs, "preprocessing": copy.deepcopy(state),
            "label_mapping": deep.label_mapping(found), "options": options,
            "dataset_fingerprint": fingerprint, "split_fingerprint": split_fingerprint,
            "preprocessor_sha256": artifacts.sha256(preprocessor) if preprocessor else None,
            "environment": env,
        }
        if transformer is not None:
            state["transformer"] = transformer

        def report(event):
            context.metric(event)
            if event["kind"] == "step":
                context.progress("Training", event["epoch"], event["epochs"], "epochs")
            elif event["kind"] == "phase":
                context.progress("Validating", event["epoch"], event["epochs"], "epochs")

        def save(name, content):
            path = folder / f"{name}.pt"
            partial = path.with_name(path.name + ".part")
            try:
                torch.save(header | content, partial)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
            _keep(context, run_id, root, path, "checkpoint" if name == "last" else "best_checkpoint", partial)
            partial.replace(path)

        engine = trainer.Trainer(
            model, train_set, val_set, found.task, options, loss_function, device,
            evaluate=lambda logits: trainer.score(logits, found.task, found.y[val_rows], found.classes, found.positive),
            save=save, report=report, stop=stop, log=context.log)
        if previous:
            newest, kept = previous
            engine.resume(newest)
            save("last", newest)  # this run can itself be resumed before it finishes an epoch
            save("best", kept)
            context.log(f"Resumed after epoch {newest['epoch']} of {options['epochs']}.")
        outcome = engine.fit()
        if previous:
            outcome["resumed_after_epoch"] = previous[0]["epoch"]

        context.check_cancelled()
        context.progress("Saving the model")
        best = folder / "best.pt"
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"])

        def logits(dataset):
            return trainer.predict(model, dataset, options["batch_size"], device, stop)

        result: dict = {"history": outcome.pop("history"), "training": outcome, "timing": {}}
        sample = np.unique(positions)
        if len(sample) > TRAIN_REPORT_ROWS:
            sample = np.sort(np.random.default_rng(found.seed).choice(sample, TRAIN_REPORT_ROWS, replace=False))
        result["train"], _, _ = _measure(found, logits, data.dataset(found, state, sample, cache), sample)
        validation = None
        if val_set is not None:
            result["val"], result["timing"]["validation"], validation = _measure(found, logits, val_set, val_rows)

        relative = lambda p: (p.relative_to(root).as_posix(), artifacts.sha256(p))  # noqa: E731
        reloaded = checkpoint.load(root, relative(best), relative(preprocessor) if preprocessor else None, device.type)
        probe = data.dataset(found, reloaded.state, found.rows["train"][:50], {})
        if not torch.allclose(reloaded.logits(probe), logits(probe), atol=1e-5):
            raise AppError(500, "artifact_mismatch", "The reloaded model does not reproduce its outputs.")
        context.log(f"Saved the best model (epoch {outcome['best_epoch']}) and reloaded it: outputs match.")
        context.check_cancelled()

    device_info = {"device": device.type, "device_name": torch.cuda.get_device_name(0) if device.type == "cuda"
                   else "CPU", "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
                   "cuda": torch.version.cuda if device.type == "cuda" else None}
    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        session.execute(delete(models.ArtifactReference).where(
            models.ArtifactReference.owner_id == run_id, models.ArtifactReference.kind.in_(UNFINISHED)))
        session.add(_record(run_id, root, best, "model"))
        session.add(_record(run_id, root, folder / "last.pt", "checkpoint"))
        if preprocessor:
            session.add(_record(run_id, root, preprocessor, "preprocessor"))
        if validation:
            store.save(session, root, run_id, "val", *validation)
        run.metrics_json = result
        run.summary_json = summary | {"loss_weights": weights, "label_mapping": header["label_mapping"]}
        run.env_json = env | device_info | {"peak_memory_bytes": tracking.peak_memory(), "deterministic": flags}
        run.state, run.finished_at = "succeeded", utcnow()


def evaluate(context, run_id: str, root: Path) -> None:
    from classyra.dl import checkpoint, data, problem

    context.progress("Loading the saved model")
    stop = _Stop(context)
    with context.sessions() as session:
        run = session.get(models.ExperimentRun, run_id)
        files = {a.kind: (a.rel_path, a.sha256) for a in training.artifacts_of(session, run_id)}
        if "model" not in files:
            raise AppError(409, "artifact_missing", "This run has no saved model.")
        config = run.config_json
        found = problem.DeepProblem(Data(session, config["dataset_id"]), config["split_id"], config)
        if found.data.version.fingerprint != run.dataset_fingerprint or found.split.fingerprint != run.split_fingerprint:
            raise AppError(409, "data_changed", "The dataset or split is not the one this model was trained with.")
        predictor = checkpoint.load(root, files["model"], files.get("preprocessor"), run.env_json["device"])
        if found.classes != predictor.classes:
            raise AppError(409, "data_changed", "The classes differ from the ones this model knows.")
        context.progress("Scoring the test part")
        rows = found.rows["test"]
        size = config["training"]["batch_size"]
        report, timing, outputs = _measure(found, lambda d: predictor.logits(d, size, stop),
                                  data.dataset(found, predictor.state, rows, {}), rows)
    with context.sessions.begin() as session:
        run = session.get(models.ExperimentRun, run_id)
        store.save(session, root, run_id, "test", *outputs)
        run.test_json = report
        run.metrics_json = run.metrics_json | {"timing": run.metrics_json.get("timing", {}) | {"test": timing}}
        run.test_evaluation_count += 1
        count = run.test_evaluation_count
    context.log(f"Evaluated the reloaded model on {report['samples']:,} test rows (evaluation {count}), "
                f"{timing['ms_per_sample']} ms per row.")
