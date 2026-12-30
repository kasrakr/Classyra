from alembic import context

from classyra.config import Settings
from classyra.db.base import Base
from classyra.db.models import Task  # noqa: F401  (registers all tables)
from classyra.db.session import make_engine


def run(connection) -> None:
    # render_as_batch: SQLite cannot ALTER most things in place.
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


existing = context.config.attributes.get("connection")
if existing is not None:
    run(existing)
else:  # `alembic` command line
    settings = Settings()
    settings.ensure_directories()
    with make_engine(settings.database_path).begin() as connection:
        run(connection)
