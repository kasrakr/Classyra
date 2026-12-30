import os
import tempfile

from fastapi import APIRouter, Request
from sqlalchemy import text

from classyra import __version__
from classyra.api.deps import SessionDep, SettingsDep
from classyra.repositories.entities import DatasetRepository, ExperimentRepository, ExperimentRunRepository
from classyra.schemas.api import Health, LibrarySummary, Limits, SettingsView

router = APIRouter(tags=["system"])


def _writable(directory) -> bool:
    try:
        with tempfile.TemporaryFile(dir=directory):
            return os.path.isdir(directory)
    except OSError:
        return False


@router.get("/health", response_model=Health)
def health(request: Request, session: SessionDep, settings: SettingsDep):
    try:
        session.execute(text("SELECT version_num FROM alembic_version")).one()
        database = True
    except Exception:
        database = False
    writable = _writable(settings.data_dir)
    worker = request.app.state.tasks.alive
    return Health(
        status="ok" if database and writable and worker else "degraded",
        version=__version__,
        database=database,
        data_dir_writable=writable,
        worker=worker,
        # No ML library is installed yet, so no accelerator has been probed.
        device="not detected yet",
    )


@router.get("/settings", response_model=SettingsView)
def read_settings(settings: SettingsDep):
    return SettingsView(
        host=settings.host,
        port=settings.port,
        database_path=str(settings.database_path),
        dataset_root=str(settings.dataset_root),
        artifact_root=str(settings.artifact_root),
        report_root=str(settings.report_root),
        device=settings.device,
        limits=Limits(**{name: getattr(settings, name) for name in Limits.model_fields}),
    )


@router.get("/library/summary", response_model=LibrarySummary)
def library_summary(session: SessionDep):
    return LibrarySummary(
        datasets=DatasetRepository(session).count(),
        experiments=ExperimentRepository(session).count(),
        runs=ExperimentRunRepository(session).count(),
    )
