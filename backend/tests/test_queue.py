"""The run queue: priorities decide which waiting task starts next."""

from .conftest import HEADERS, wait_for
from .test_training import request, split, table


def count(client, steps=3, delay=20):
    return client.post("/api/v1/tasks/test", json={"steps": steps, "delay_ms": delay},
                       headers=HEADERS).json()["task_id"]


def prioritize(client, task_id, priority):
    return client.put(f"/api/v1/tasks/{task_id}/priority", json={"priority": priority}, headers=HEADERS)


def queue(client):
    return client.get("/api/v1/tasks/queue").json()


def test_priority_then_age_decides_the_order(client):
    blocker = count(client, steps=30, delay=100)  # holds the single worker while the others line up
    wait_for(client, blocker, "running")
    first, second, third = count(client), count(client), count(client)
    assert [e["task"]["id"] for e in queue(client)["queued"]] == [first, second, third]

    assert prioritize(client, third, "high").json()["priority"] == "high"
    assert prioritize(client, first, "low").status_code == 200
    found = queue(client)
    assert found["workers"] == 1 and [e["task"]["id"] for e in found["running"]] == [blocker]
    assert [e["task"]["id"] for e in found["queued"]] == [third, second, first]
    assert prioritize(client, blocker, "high").json()["code"] == "task_not_queued"
    assert prioritize(client, "nothing", "high").status_code == 404
    assert prioritize(client, second, "urgent").status_code == 422

    finished = [wait_for(client, t, "succeeded", timeout=60)["finished_at"] for t in (third, second, first)]
    assert finished == sorted(finished)
    assert queue(client)["queued"] == [] and prioritize(client, third, "low").status_code == 409


def test_a_queued_run_is_named(client):
    dataset = table(client)
    made = split(client, dataset)
    blocker = count(client, steps=100, delay=100)  # importing needs the worker, so block it only now
    wait_for(client, blocker, "running")
    started = client.post("/api/v1/runs", json=request(dataset, made, "logistic_regression"), headers=HEADERS).json()
    entry = queue(client)["queued"][0]
    assert entry["run_id"] == started["run_id"] and entry["label"].endswith("run 1 · Logistic regression")
    client.post(f"/api/v1/tasks/{blocker}/cancel", headers=HEADERS)
    wait_for(client, started["task_id"], "succeeded", timeout=60)
