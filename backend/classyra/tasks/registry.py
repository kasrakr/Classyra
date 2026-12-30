"""Task handlers, run inside a worker process. Each takes (context, payload)."""

import time

from classyra.tasks import analysis, imports, training


class Cancelled(Exception):
    pass


def test_task(context, payload: dict) -> None:
    """Counts real steps with a delay. Exists to prove the task pipeline; it computes nothing."""
    steps, delay = payload["steps"], payload["delay_ms"] / 1000
    context.progress("Counting", 0, steps, "steps")
    for step in range(1, steps + 1):
        context.check_cancelled()
        time.sleep(delay)
        if payload.get("fail_at") == step:
            raise RuntimeError(f"Test task was asked to fail at step {step}.")
        context.progress("Counting", step, steps, "steps")


HANDLERS = {
    "test.count": test_task,
    "import.inspect": imports.inspect,
    "import.register": imports.register,
    "synthetic.generate": imports.generate_synthetic,
    "run.train": training.train,
    "run.evaluate": training.evaluate,
    "run.analyze": analysis.analyze,
}
