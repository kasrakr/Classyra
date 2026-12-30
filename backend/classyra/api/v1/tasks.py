import asyncio
import json
from typing import Annotated, Literal

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import StreamingResponse

from classyra.api.deps import SessionDep
from classyra.db.base import utcnow
from classyra.domain.tasks import ACTIVE, TERMINAL, TaskState
from classyra.errors import AppError
from classyra.repositories.tasks import TaskRepository
from classyra.schemas.api import PRIORITIES, PriorityUpdate, Queue, QueueEntry, Task, TaskRef, TestTaskCreate
from classyra.schemas.common import Page
from classyra.services import queue

router = APIRouter(prefix="/tasks", tags=["tasks"])


def _require(repository: TaskRepository, task_id: str):
    task = repository.get(task_id)
    if task is None:
        raise AppError(404, "task_not_found", "No task has this ID.")
    return task


@router.post("/test", status_code=202, response_model=TaskRef)
def create_test_task(body: TestTaskCreate, session: SessionDep):
    with session.begin():
        task = TaskRepository(session).create("test.count", body.model_dump())
    return TaskRef(task_id=task.id)


@router.get("", response_model=Page[Task])
def list_tasks(
    session: SessionDep,
    state: Literal["active", "all"] = "all",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    repository = TaskRepository(session)
    if state == "active":
        rows = repository.in_states(ACTIVE)[offset : offset + limit]
        total = repository.count_in_states(ACTIVE)
    else:
        rows, total = repository.list(limit, offset), repository.count()
    return Page[Task](items=[Task.from_row(row) for row in rows], total=total, limit=limit, offset=offset)


@router.get("/queue", response_model=Queue)
def read_queue(session: SessionDep, request: Request):
    found = queue.view(session, request.app.state.settings.max_concurrent_tasks)

    def entries(rows):
        return [QueueEntry(task=Task.from_row(task), label=label and label[0], run_id=label and label[1])
                for task, label in rows]

    return Queue(workers=found["workers"], running=entries(found["running"]), queued=entries(found["queued"]))


@router.put("/{task_id}/priority", response_model=Task)
def set_priority(task_id: str, body: PriorityUpdate, session: SessionDep):
    with session.begin():
        repository = TaskRepository(session)
        _require(repository, task_id)
        if not repository.prioritize(task_id, PRIORITIES[body.priority]):
            raise AppError(409, "task_not_queued", "Only a task that is still waiting can be given a priority.")
    session.expire_all()
    return Task.from_row(repository.get(task_id))


@router.get("/{task_id}", response_model=Task)
def read_task(task_id: str, session: SessionDep):
    return Task.from_row(_require(TaskRepository(session), task_id))


@router.post("/{task_id}/cancel", response_model=Task)
def cancel_task(task_id: str, session: SessionDep):
    with session.begin():
        repository = TaskRepository(session)
        _require(repository, task_id)
        now = utcnow()
        # A queued task has no worker, so it is cancelled at once; a running one must stop first.
        if not repository.transition(task_id, TaskState.cancelled, cancel_requested_at=now):
            if not repository.transition(task_id, TaskState.cancelling, cancel_requested_at=now):
                if repository.get(task_id).state != TaskState.cancelling:
                    raise AppError(409, "task_finished", "This task has already finished.")
    session.expire_all()
    return Task.from_row(repository.get(task_id))


@router.get(
    "/{task_id}/events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def task_events(
    task_id: str,
    request: Request,
    last_event_id: Annotated[int, Header(ge=0)] = 0,
):
    sessions = request.app.state.sessions

    def read(after: int):
        with sessions() as session:
            repository = TaskRepository(session)
            task = repository.get(task_id)
            if task is None:
                return None, []
            # State is read before events, so a terminal state implies its event is visible.
            return TaskState(task.state), [
                (e.seq, {"seq": e.seq, "type": e.type, "data": e.data_json, "at": e.created_at.isoformat()})
                for e in repository.events_after(task_id, after)
            ]

    if (await asyncio.to_thread(read, last_event_id))[0] is None:
        raise AppError(404, "task_not_found", "No task has this ID.")

    async def stream():
        seq, idle = last_event_id, 0.0
        yield "retry: 2000\n\n"
        while not await request.is_disconnected() and not request.app.state.shutting_down.is_set():
            state, events = await asyncio.to_thread(read, seq)
            for seq, event in events:
                yield f"id: {seq}\ndata: {json.dumps(event)}\n\n"
            if state in TERMINAL and not events:
                return
            idle = 0.0 if events else idle + 0.25
            if idle >= 15:
                yield ": keep-alive\n\n"
                idle = 0.0
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
