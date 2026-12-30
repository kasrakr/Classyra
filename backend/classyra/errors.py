"""One error envelope (application/problem+json) for every failure."""

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from classyra.schemas.common import FieldProblem, Problem

log = logging.getLogger("classyra.errors")


class AppError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail


def problem(status: int, code: str, detail: str, fields: list[FieldProblem] | None = None) -> JSONResponse:
    body = Problem(title=HTTPStatus(status).phrase, status=status, detail=detail, code=code, fields=fields)
    return JSONResponse(body.model_dump(exclude_none=True), status_code=status, media_type="application/problem+json")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        return problem(exc.status, exc.code, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError):
        fields = [
            FieldProblem(field=".".join(str(part) for part in error["loc"]), message=error["msg"])
            for error in exc.errors()
        ]
        return problem(422, "validation_error", "The request is not valid.", fields)

    @app.exception_handler(OSError)
    async def disk_error(_: Request, exc: OSError):
        from classyra.storage import explain

        detail = explain(exc)
        log.error("file operation failed", exc_info=exc)
        return problem(507 if detail else 500, "disk_full" if detail else "file_error",
                       detail or "A file could not be read or written. See the backend log.")

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return problem(exc.status_code, "not_found" if exc.status_code == 404 else "http_error", str(exc.detail))
