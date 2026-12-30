"""Starts queued tasks in worker processes and settles tasks whose worker is gone."""

import logging
import multiprocessing
import threading
from datetime import timedelta

from classyra.config import Settings
from classyra.db.base import utcnow
from classyra.domain.tasks import TaskState
from classyra.repositories.tasks import TaskRepository
from classyra.tasks.worker import run_task

log = logging.getLogger("classyra.tasks")
RUNNING = (TaskState.running, TaskState.cancelling)


class TaskManager:
    def __init__(self, settings: Settings, sessions):
        self.settings, self.sessions = settings, sessions
        self.processes: dict[str, multiprocessing.process.BaseProcess] = {}
        self._context = multiprocessing.get_context("spawn")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="task-manager", daemon=True)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        for task_id, process in self.processes.items():
            process.terminate()
            process.join(timeout=5)
            self._settle(task_id, TaskState.interrupted, "The backend stopped while this task was running.")
        self.processes.clear()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.exception("task manager tick failed")
            self._stop.wait(self.settings.task_poll_seconds)

    def tick(self) -> None:
        self._reap()
        self._force_cancel()
        self._sweep_orphans()
        self._start_queued()

    def _settle(self, task_id: str, state: TaskState, detail: str | None = None) -> None:
        error = {"code": f"task_{state}", "detail": detail} if detail else None
        with self.sessions.begin() as session:
            TaskRepository(session).transition(task_id, state, error_json=error)

    def _reap(self) -> None:
        for task_id, process in list(self.processes.items()):
            if process.is_alive():
                continue
            process.join()
            del self.processes[task_id]
            with self.sessions() as session:
                state = TaskRepository(session).get(task_id).state
            # A healthy worker records its own end; reaching here means it died first.
            if state == TaskState.cancelling:
                self._settle(task_id, TaskState.cancelled)
            elif state == TaskState.running:
                self._settle(task_id, TaskState.failed, f"Worker exited with code {process.exitcode}.")

    def _force_cancel(self) -> None:
        limit = utcnow() - timedelta(seconds=self.settings.cancel_grace_seconds)
        with self.sessions() as session:
            overdue = [
                task.id
                for task in TaskRepository(session).in_states([TaskState.cancelling])
                if task.cancel_requested_at and task.cancel_requested_at <= limit
            ]
        for task_id in overdue:
            if process := self.processes.get(task_id):
                process.terminate()  # the next _reap records it as cancelled

    def _sweep_orphans(self) -> None:
        """Tasks left by an earlier backend run have no process here and a stale heartbeat."""
        limit = utcnow() - timedelta(seconds=self.settings.heartbeat_timeout_seconds)
        with self.sessions() as session:
            orphans = [
                task.id
                for task in TaskRepository(session).in_states(RUNNING)
                if task.id not in self.processes and (task.heartbeat_at is None or task.heartbeat_at < limit)
            ]
        for task_id in orphans:
            self._settle(task_id, TaskState.interrupted, "The backend restarted while this task was running.")

    def _start_queued(self) -> None:
        free = self.settings.max_concurrent_tasks - len(self.processes)
        if free <= 0:
            return
        with self.sessions() as session:
            queued = [t.id for t in TaskRepository(session).queued(free)]
        for task_id in queued:
            with self.sessions.begin() as session:
                claimed = TaskRepository(session).transition(
                    task_id, TaskState.running, started_at=utcnow(), heartbeat_at=utcnow(), stage="Starting worker"
                )
            if not claimed:
                continue
            process = self._context.Process(
                target=run_task, args=(str(self.settings.database_path), task_id), daemon=True
            )
            try:
                process.start()
            except Exception as error:
                log.exception("worker did not start", extra={"task_id": task_id})
                self._settle(task_id, TaskState.failed, f"Worker did not start: {error}")
                continue
            self.processes[task_id] = process
            with self.sessions.begin() as session:
                TaskRepository(session).set_fields(task_id, worker_pid=process.pid)
