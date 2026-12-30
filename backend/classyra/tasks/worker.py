"""Entry point of a spawned worker process (spawn behaves the same on Windows, macOS, Linux)."""

import logging
import multiprocessing
import os
import signal
import threading
import time
from pathlib import Path

from classyra.db.base import utcnow
from classyra.db.session import make_engine, make_sessions
from classyra.domain.tasks import TaskState
from classyra.logging_setup import JsonFormatter
from classyra.repositories.tasks import TaskRepository
from classyra.storage import explain
from classyra.tasks.registry import HANDLERS, Cancelled

log = logging.getLogger("classyra.worker")


class TaskContext:
    def __init__(self, sessions, task_id: str):
        self.sessions, self.task_id = sessions, task_id

    def progress(self, stage: str, current: int | None = None, total: int | None = None, unit: str | None = None):
        with self.sessions.begin() as session:
            TaskRepository(session).progress(self.task_id, stage, current, total, unit)

    def log(self, message: str) -> None:
        """A line the person can read on the run page."""
        with self.sessions.begin() as session:
            TaskRepository(session).add_event(self.task_id, "log", {"message": message[:2000]})

    def metric(self, data: dict) -> None:
        """Live training telemetry."""
        with self.sessions.begin() as session:
            TaskRepository(session).add_event(self.task_id, "metric", data)

    def check_cancelled(self) -> None:
        with self.sessions() as session:
            if TaskRepository(session).get(self.task_id).cancel_requested_at is not None:
                raise Cancelled


def _heartbeat(sessions, task_id: str) -> None:
    parent = multiprocessing.parent_process()
    while True:
        if parent is not None and not parent.is_alive():
            os._exit(1)  # never outlive the API process
        try:
            with sessions.begin() as session:
                TaskRepository(session).set_fields(task_id, heartbeat_at=utcnow())
        except Exception:
            log.warning("heartbeat failed", exc_info=True)
        time.sleep(1)


def run_task(database_path: str, task_id: str) -> None:
    # Ctrl+C reaches every process in the console. The API process decides when workers stop,
    # so that a shutdown is recorded as "interrupted" and not as a failure.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    sessions = make_sessions(make_engine(Path(database_path)))
    threading.Thread(target=_heartbeat, args=(sessions, task_id), daemon=True).start()

    def finish(state: TaskState, **values) -> None:
        with sessions.begin() as session:
            TaskRepository(session).transition(task_id, state, **values)

    try:
        with sessions() as session:
            task = TaskRepository(session).get(task_id)
            kind, payload = task.kind, task.payload_json
        context = TaskContext(sessions, task_id)
        context.check_cancelled()
        result = HANDLERS[kind](context, payload)
    except Cancelled:
        finish(TaskState.cancelled)
    except Exception as error:
        log.exception("task failed", extra={"task_id": task_id})
        finish(TaskState.failed, error_json={"code": "task_error", "detail": explain(error) or str(error)})
    else:
        finish(TaskState.succeeded, result_ref=result)
