"""Task states and the only transitions allowed between them."""

from enum import StrEnum


class TaskState(StrEnum):
    queued = "queued"
    running = "running"
    cancelling = "cancelling"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"
    interrupted = "interrupted"


TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.queued: {TaskState.running, TaskState.cancelled},
    TaskState.running: {TaskState.cancelling, TaskState.succeeded, TaskState.failed, TaskState.interrupted},
    TaskState.cancelling: {TaskState.succeeded, TaskState.failed, TaskState.cancelled, TaskState.interrupted},
}

TERMINAL = {TaskState.succeeded, TaskState.failed, TaskState.cancelled, TaskState.interrupted}
ACTIVE = {TaskState.queued, TaskState.running, TaskState.cancelling}


def sources(target: TaskState) -> list[TaskState]:
    return [state for state, targets in TRANSITIONS.items() if target in targets]
