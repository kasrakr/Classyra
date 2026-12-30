import multiprocessing

import uvicorn

from classyra.config import Settings
from classyra.main import create_app


def main() -> None:
    settings = Settings()
    # Open progress streams would otherwise keep Ctrl+C waiting until their tasks end.
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_config=None, timeout_graceful_shutdown=2)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
