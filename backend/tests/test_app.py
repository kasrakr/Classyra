import json
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from classyra.config import Settings
from classyra.db import models
from classyra.db.base import Base
from classyra.db.session import make_engine, upgrade_database
from classyra.main import create_app
from classyra.repositories.entities import (
    ArtifactRepository,
    DatasetRepository,
    DatasetVersionRepository,
    ExperimentRepository,
    ExperimentRunRepository,
    ModelDefinitionRepository,
)

from .conftest import HEADERS


def test_health(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok"
    assert body["database"] and body["data_dir_writable"] and body["worker"]


def test_database_initialization(client, settings):
    assert settings.database_path.is_file()
    tables = set(inspect(make_engine(settings.database_path)).get_table_names())
    assert {
        "datasets", "dataset_versions", "model_definitions", "experiments",
        "experiment_runs", "artifacts", "tasks", "task_events", "alembic_version",
    } <= tables


def test_migrations_match_models_and_rerun_safely(tmp_path):
    engine = make_engine(tmp_path / "m.db")
    upgrade_database(engine)
    upgrade_database(engine)
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []


def test_repositories_round_trip_and_foreign_keys(client):
    sessions = client.app.state.sessions
    with sessions.begin() as session:
        dataset = DatasetRepository(session).add(models.Dataset(name="d", modality="tabular", source="upload"))
        version = DatasetVersionRepository(session).add(
            models.DatasetVersion(dataset_id=dataset.id, number=1, state="ready")
        )
        definition = ModelDefinitionRepository(session).add(models.ModelDefinition(key="k", family="classical"))
        experiment = ExperimentRepository(session).add(models.Experiment(name="e", version_id=version.id))
        run = ExperimentRunRepository(session).add(
            models.ExperimentRun(
                experiment_id=experiment.id, number=1, model_definition_id=definition.id, state="queued"
            )
        )
        ArtifactRepository(session).add(
            models.ArtifactReference(
                owner_type="run", owner_id=run.id, kind="log", rel_path="runs/x/log.txt", sha256="0" * 64, size_bytes=1
            )
        )
    with sessions() as session:
        assert ExperimentRunRepository(session).get(run.id).experiment_id == experiment.id
        assert DatasetRepository(session).get(dataset.id).created_at.tzinfo is not None
    with pytest.raises(IntegrityError), sessions.begin() as session:
        ExperimentRepository(session).add(models.Experiment(name="orphan", version_id="missing"))
    assert client.get("/api/v1/library/summary").json() == {"datasets": 1, "experiments": 1, "runs": 1}


def test_loopback_default():
    assert Settings(_env_file=None).host == "127.0.0.1"


def test_comma_lists_from_environment(monkeypatch):
    monkeypatch.setenv("CLASSYRA_ALLOWED_ORIGINS", "http://a:1, http://b:2")
    assert Settings(_env_file=None).allowed_origins == ["http://a:1", "http://b:2"]


def test_bad_origin_host_and_missing_header_rejected(client):
    for response, status, code in [
        (client.get("/api/v1/health", headers={"Origin": "http://evil.example"}), 403, "bad_origin"),
        (client.get("/api/v1/health", headers={"Host": "evil.example"}), 400, "bad_host"),
        (client.post("/api/v1/tasks/test", json={}), 403, "missing_client_header"),
    ]:
        assert response.status_code == status
        assert response.json()["code"] == code
        assert response.headers["content-type"] == "application/problem+json"


def test_allowed_origin_gets_cors(client):
    response = client.get("/api/v1/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert response.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"


def test_errors_use_one_envelope(client):
    invalid = client.post("/api/v1/tasks/test", json={"steps": 0}, headers=HEADERS)
    assert invalid.status_code == 422
    assert invalid.json()["fields"][0]["field"] == "body.steps"
    missing = client.get("/api/v1/nope")
    assert missing.status_code == 404 and missing.json()["code"] == "not_found"
    assert client.get("/api/v1/tasks/unknown/events").json()["code"] == "task_not_found"


def test_openapi_snapshot_is_current():
    """frontend/openapi.json feeds the generated TypeScript types; regenerate it when the API changes."""
    committed = Path(__file__).resolve().parents[2] / "frontend" / "openapi.json"
    assert json.loads(committed.read_text(encoding="utf-8")) == create_app(Settings(_env_file=None)).openapi()


def test_work_is_refused_when_the_disk_would_fill(client, settings):
    settings.min_free_bytes = 10**18
    response = client.post("/api/v1/imports", headers=HEADERS,
                           json={"modality": "tabular", "files": [{"name": "a.csv", "size_bytes": 10}]})
    assert response.status_code == 507 and response.json()["code"] == "disk_full"
    assert "free" in response.json()["detail"]


def test_resource_failures_are_explained_in_plain_words():
    import errno

    from classyra.storage import explain

    assert "disk is full" in explain(OSError(errno.ENOSPC, "No space left on device"))
    assert "graphics card" in explain(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert "ran out of memory" in explain(MemoryError())
    assert explain(ValueError("bad label")) is None
