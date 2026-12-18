"""Shared HTTP helpers: read a JSON body strictly, and answer errors as {"detail": "..."}."""

from __future__ import annotations

import json
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

UNEXPECTED_ERROR = "The simulator hit an unexpected error; see the server log."
HTTP_BAD_REQUEST = 400
HTTP_UNPROCESSABLE = 422
HTTP_SERVER_ERROR = 500


class BadRequest(Exception):
    """Carries an HTTP status and a user-facing message out of a request helper."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


async def json_body(request: Request) -> Any:
    try:
        return json.loads(await request.body(), parse_constant=_reject_non_finite)
    except ValueError as error:  # bad JSON, bad UTF-8, or NaN/Infinity
        raise BadRequest(HTTP_BAD_REQUEST, "The request body is not valid JSON") from error


def _reject_non_finite(name: str) -> float:
    raise ValueError(f"{name} is not a valid number")


def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status_code)
