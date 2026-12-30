import json
import time

import pytest
from fastapi.testclient import TestClient

from classyra.config import Settings
from classyra.main import create_app

HEADERS = {"X-Classyra-Client": "tests"}


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data with space",
        artifact_root=tmp_path / "artifacts",
        report_root=tmp_path / "reports",
        cancel_grace_seconds=3,
        heartbeat_timeout_seconds=3,
        task_poll_seconds=0.05,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as test_client:
        yield test_client


def wait_for(client, task_id, *states, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = client.get(f"/api/v1/tasks/{task_id}").json()
        if task["state"] in states:
            return task
        time.sleep(0.05)
    raise AssertionError(f"task stayed {task['state']}, wanted {states}")


def sse_events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
