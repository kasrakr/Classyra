"""What is waiting for a worker, in the order it will start."""

from sqlalchemy import select

from classyra.db import models
from classyra.domain.tasks import TaskState
from classyra.repositories.tasks import TaskRepository
from classyra.services import training


def view(session, workers: int) -> dict:
    repository = TaskRepository(session)
    running = repository.in_states([TaskState.running, TaskState.cancelling], oldest_first=True)
    waiting = repository.queued()
    labels = _labels(session, [t.id for t in (*running, *waiting)])
    return {"workers": workers, "running": [(t, labels.get(t.id)) for t in running],
            "queued": [(t, labels.get(t.id)) for t in waiting]}


def _labels(session, task_ids: list[str]) -> dict[str, tuple[str, str]]:
    """task id -> (what run it is, the run's id), for tasks that belong to a run."""
    run = models.ExperimentRun
    found = session.execute(
        select(run, models.Experiment.name).join(models.Experiment, models.Experiment.id == run.experiment_id)
        .where(run.task_id.in_(task_ids) | run.evaluation_task_id.in_(task_ids))
    )
    result = {}
    for row, experiment in found:
        label = f"{experiment}, run {row.number} · {training.model_name(row.model_key)}"
        for task_id in (row.task_id, row.evaluation_task_id):
            if task_id:
                result[task_id] = (label, row.id)
    return result
