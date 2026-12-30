import time
from datetime import timedelta

from fastapi.testclient import TestClient

from classyra.db.base import utcnow
from classyra.db.session import make_engine, make_sessions, upgrade_database
from classyra.domain.tasks import TaskState
from classyra.main import create_app
from classyra.repositories.tasks import TaskRepository

from .conftest import HEADERS, sse_events, wait_for


def start(client, **body):
    response = client.post("/api/v1/tasks/test", json=body, headers=HEADERS)
    assert response.status_code == 202
    return response.json()["task_id"]


def cancel(client, task_id):
    return client.post(f"/api/v1/tasks/{task_id}/cancel", headers=HEADERS)


def test_task_succeeds_with_counted_progress(client):
    task_id = start(client, steps=3, delay_ms=10)
    task = wait_for(client, task_id, "succeeded", "failed")
    assert task["state"] == "succeeded"
    assert task["progress"]["current"] == task["progress"]["total"] == 3
    assert task["finished_at"]


def test_task_failure_is_reported_not_hidden(client):
    task = wait_for(client, start(client, steps=5, delay_ms=10, fail_at=2), "succeeded", "failed")
    assert task["state"] == "failed"
    assert "step 2" in task["error"]["detail"]
    assert task["progress"]["current"] == 1


def test_cancel_running_and_queued(client):
    running = start(client, steps=200, delay_ms=100)
    queued = start(client, steps=1, delay_ms=0)
    deadline = time.monotonic() + 30
    while not client.get(f"/api/v1/tasks/{running}").json()["progress"]["current"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert client.get(f"/api/v1/tasks/{queued}").json()["state"] == "queued"  # one at a time
    assert client.get("/api/v1/tasks?state=active").json()["total"] == 2

    assert cancel(client, queued).json()["state"] == "cancelled"
    assert cancel(client, running).json()["state"] in ("cancelling", "cancelled")
    task = wait_for(client, running, "cancelled")
    assert task["progress"]["current"] < 200
    assert cancel(client, running).status_code == 409


def test_sse_replays_and_resumes(client):
    task_id = start(client, steps=3, delay_ms=10)
    wait_for(client, task_id, "succeeded")
    events = sse_events(client.get(f"/api/v1/tasks/{task_id}/events").text)
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert events[0]["data"]["state"] == "queued"
    assert events[-1]["data"]["state"] == "succeeded"
    resumed = sse_events(client.get(f"/api/v1/tasks/{task_id}/events", headers={"Last-Event-ID": "3"}).text)
    assert resumed == events[3:]


def test_restart_marks_interrupted_and_keeps_queued(settings):
    settings.ensure_directories()
    engine = make_engine(settings.database_path)
    upgrade_database(engine)
    with make_sessions(engine).begin() as session:
        repository = TaskRepository(session)
        abandoned = repository.create("test.count", {"steps": 1, "delay_ms": 0}).id
        repository.transition(abandoned, TaskState.running, heartbeat_at=utcnow() - timedelta(minutes=1))
        waiting = repository.create("test.count", {"steps": 1, "delay_ms": 0}).id
    engine.dispose()

    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as client:
        assert wait_for(client, abandoned, "interrupted")["error"]["code"] == "task_interrupted"
        assert wait_for(client, waiting, "succeeded")


def test_stopping_the_backend_interrupts_the_running_task(settings):
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as client:
        task_id = start(client, steps=200, delay_ms=100)
        wait_for(client, task_id, "running")
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as client:
        assert client.get(f"/api/v1/tasks/{task_id}").json()["state"] == "interrupted"
