from collections.abc import Iterable, Sequence

from sqlalchemy import func, insert, literal, select, update

from classyra.db.base import utcnow
from classyra.db.models import Task, TaskEvent
from classyra.domain.tasks import TERMINAL, TaskState, sources
from classyra.repositories.base import Repository


class TaskRepository(Repository[Task]):
    model = Task

    def create(self, kind: str, payload: dict) -> Task:
        task = self.add(Task(kind=kind, state=TaskState.queued, stage="Queued", payload_json=payload))
        self.add_event(task.id, "state", {"state": TaskState.queued, "stage": "Queued"})
        return task

    def transition(self, task_id: str, target: TaskState, **values) -> bool:
        """Move to `target` only from a legal state, atomically. Records the event."""
        if target in TERMINAL:
            values.setdefault("finished_at", utcnow())
        values.setdefault("stage", target.capitalize())
        result = self.session.execute(
            update(Task).where(Task.id == task_id, Task.state.in_(sources(target))).values(state=target, **values)
        )
        if result.rowcount != 1:
            return False
        data = {"state": target, "stage": values["stage"]}
        if values.get("error_json"):
            data["error"] = values["error_json"]
        self.add_event(task_id, "state", data)
        return True

    def progress(self, task_id: str, stage: str, current: int | None, total: int | None, unit: str | None) -> None:
        self.session.execute(
            update(Task)
            .where(Task.id == task_id)
            .values(stage=stage, current=current, total=total, unit=unit, heartbeat_at=utcnow())
        )
        self.add_event(task_id, "progress", {"stage": stage, "current": current, "total": total, "unit": unit})

    def set_fields(self, task_id: str, **values) -> None:
        self.session.execute(update(Task).where(Task.id == task_id).values(**values))

    def add_event(self, task_id: str, type_: str, data: dict) -> None:
        # One INSERT ... SELECT so two processes cannot allocate the same seq.
        next_seq = select(
            literal(task_id),
            func.coalesce(func.max(TaskEvent.seq), 0) + 1,
            literal(type_),
            literal(data, TaskEvent.data_json.type),
            literal(utcnow(), TaskEvent.created_at.type),
        ).where(TaskEvent.task_id == task_id)
        self.session.execute(
            insert(TaskEvent).from_select(["task_id", "seq", "type", "data_json", "created_at"], next_seq)
        )

    def events_after(self, task_id: str, seq: int, limit: int = 200) -> Sequence[TaskEvent]:
        query = (
            select(TaskEvent)
            .where(TaskEvent.task_id == task_id, TaskEvent.seq > seq)
            .order_by(TaskEvent.seq)
            .limit(limit)
        )
        return self.session.scalars(query).all()

    def in_states(self, states: Iterable[TaskState], limit: int | None = None, oldest_first: bool = False):
        order = Task.created_at.asc() if oldest_first else Task.created_at.desc()
        query = select(Task).where(Task.state.in_(list(states))).order_by(order)
        if limit is not None:
            query = query.limit(limit)
        return self.session.scalars(query).all()

    def queued(self, limit: int | None = None):
        """Waiting tasks in the order they will start."""
        query = (select(Task).where(Task.state == TaskState.queued)
                 .order_by(Task.priority.desc(), Task.created_at.asc(), Task.id))
        if limit is not None:
            query = query.limit(limit)
        return self.session.scalars(query).all()

    def prioritize(self, task_id: str, priority: int) -> bool:
        """Only while the task still waits; the condition is part of the update, so a start cannot slip in."""
        result = self.session.execute(
            update(Task).where(Task.id == task_id, Task.state == TaskState.queued).values(priority=priority))
        if result.rowcount != 1:
            return False
        self.add_event(task_id, "priority", {"priority": priority})
        return True

    def count_in_states(self, states: Iterable[TaskState]) -> int:
        return self.session.scalar(select(func.count()).select_from(Task).where(Task.state.in_(list(states))))
