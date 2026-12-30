"""Local request protection and access logging.

Loopback binding alone does not stop a web page in the same browser from calling
localhost, so Host and Origin are checked and writes need a custom header.
"""

import logging
import time

from fastapi import FastAPI, Request
from starlette.middleware.cors import CORSMiddleware

from classyra.config import Settings
from classyra.errors import problem

log = logging.getLogger("classyra.http")
CLIENT_HEADER = "X-Classyra-Client"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _host_name(header: str) -> str:
    if header.startswith("["):
        return header[1:].split("]", 1)[0]
    return header.rsplit(":", 1)[0] if ":" in header else header


def install_middleware(app: FastAPI, settings: Settings) -> None:
    own_origins = {f"http://{host}:{settings.port}" for host in settings.allowed_hosts}
    origins = set(settings.allowed_origins) | own_origins

    @app.middleware("http")
    async def guard(request: Request, call_next):
        started = time.perf_counter()
        origin = request.headers.get("origin")
        if _host_name(request.headers.get("host", "")) not in settings.allowed_hosts:
            response = problem(400, "bad_host", "This Host is not allowed.")
        elif origin is not None and origin not in origins:
            response = problem(403, "bad_origin", "This Origin is not allowed.")
        elif request.method not in SAFE_METHODS and CLIENT_HEADER not in request.headers:
            response = problem(403, "missing_client_header", f"The {CLIENT_HEADER} header is required.")
        else:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("unhandled error", extra={"path": request.url.path})
                response = problem(500, "internal_error", "Something failed in the local server. See the log file.")
        log.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return response

    # Added last so it is outermost: error responses also carry CORS headers.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(origins),
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", CLIENT_HEADER, "Last-Event-ID"],
        expose_headers=["Content-Disposition"],
    )
