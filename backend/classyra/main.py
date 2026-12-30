import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI

from classyra import __version__
from classyra.api.v1 import analysis, datasets, evaluation, experiments, imports, observatory, system, tasks
from classyra.config import Settings
from classyra.db.session import make_engine, make_sessions, upgrade_database
from classyra.errors import install_error_handlers
from classyra.logging_setup import configure_logging
from classyra.middleware import install_middleware
from classyra.schemas.common import Problem
from classyra.tasks.manager import TaskManager

log = logging.getLogger("classyra")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.ensure_directories()
        configure_logging(settings)
        if settings.host not in ("127.0.0.1", "localhost", "::1"):
            log.warning("Classyra has no authentication; binding to %s exposes it to your network.", settings.host)
        engine = make_engine(settings.database_path)
        upgrade_database(engine)
        app.state.sessions = make_sessions(engine)
        app.state.shutting_down = asyncio.Event()
        app.state.tasks = TaskManager(settings, app.state.sessions)
        app.state.tasks.start()
        log.info("Classyra ready")
        try:
            yield
        finally:
            app.state.shutting_down.set()
            app.state.tasks.stop()
            engine.dispose()

    app = FastAPI(
        title="Classyra",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,  # the bundled docs pages load scripts from a CDN
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
        responses={"default": {"model": Problem, "description": "application/problem+json"}},
    )
    app.state.settings = settings
    install_error_handlers(app)
    install_middleware(app, settings)
    api = APIRouter(prefix="/api/v1")
    api.include_router(system.router)
    api.include_router(tasks.router)
    api.include_router(imports.router)
    api.include_router(datasets.router)
    api.include_router(analysis.router)
    api.include_router(experiments.router)
    api.include_router(evaluation.router)
    api.include_router(observatory.router)
    app.include_router(api)
    return app
