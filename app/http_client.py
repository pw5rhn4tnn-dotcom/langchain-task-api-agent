"""httpx client used by the LangChain tools to call the REST API.

This module is the single place where real network calls happen. It deliberately
does not import app.api: the tools reach the FastAPI service over HTTP at
Settings.api_base_url, never by calling the endpoint functions in-process. No
TestClient, no in-process shortcut — every call goes through httpx to a socket.

Every call returns an ApiResult instead of raising, so transport failures and
4xx/5xx responses reach the caller as data, with the HTTP status preserved.

Logging: each request and response is logged at DEBUG as
    HTTP -> POST /tasks {"title": "..."}
    HTTP <- 201 {"id": 1, ...}
Failures are logged at ERROR. Only method, path, status and body are logged;
the client sends no authentication headers, so no secret can reach the log.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

# Bodies are logged in full up to this length; longer ones are cut so the log
# stays readable in an ordinary console.
_MAX_LOGGED_BODY = 500


@dataclass(frozen=True)
class ApiResult:
    """Outcome of one HTTP call. Never raises into the caller."""

    success: bool
    #: HTTP status of the response; None when the request never reached the server.
    status_code: int | None
    #: Parsed JSON body of a successful response.
    data: Any | None
    #: Human-readable error text; None on success.
    error: str | None


@lru_cache(maxsize=1)
def get_client() -> httpx.Client:
    """Return the process-wide httpx client bound to the configured API."""
    settings = get_settings()
    logger.debug(
        "HTTP client: base_url=%s timeout=%ss",
        settings.api_base_url,
        settings.http_timeout,
    )
    return httpx.Client(
        base_url=settings.api_base_url,
        timeout=settings.http_timeout,
    )


def request(method: str, path: str, json_body: dict[str, Any] | None = None) -> ApiResult:
    """Perform one real HTTP request and return its outcome as data."""
    logger.debug(
        "HTTP -> %s %s%s",
        method,
        path,
        f" {_short(json_body)}" if json_body is not None else "",
    )

    try:
        response = get_client().request(method, path, json=json_body)
    except httpx.ConnectError as exc:
        return _failed(f"Нет соединения с API {get_settings().api_base_url}: {exc}")
    except httpx.TimeoutException as exc:
        return _failed(f"Таймаут запроса к API ({get_settings().http_timeout} с): {exc}")
    except httpx.HTTPError as exc:
        return _failed(f"Ошибка HTTP-транспорта: {type(exc).__name__}: {exc}")

    try:
        payload = response.json()
    except ValueError:
        error = f"API вернул некорректный JSON: {_short(response.text)}"
        logger.error("HTTP <- %s %s", response.status_code, error)
        return ApiResult(False, response.status_code, None, error)

    if response.is_success:
        logger.debug("HTTP <- %s %s", response.status_code, _short(payload))
        return ApiResult(True, response.status_code, payload, None)

    error = _error_message(payload)
    logger.error("HTTP <- %s %s", response.status_code, error)
    return ApiResult(False, response.status_code, None, error)


# --- One thin wrapper per endpoint of the task API ---


def create_task(title: str) -> ApiResult:
    """POST /tasks"""
    return request("POST", "/tasks", {"title": title})


def get_task(task_id: int) -> ApiResult:
    """GET /tasks/{task_id}"""
    return request("GET", f"/tasks/{task_id}")


def list_tasks() -> ApiResult:
    """GET /tasks"""
    return request("GET", "/tasks")


def update_task_status(task_id: int, status: str) -> ApiResult:
    """PATCH /tasks/{task_id}"""
    return request("PATCH", f"/tasks/{task_id}", {"status": status})


# --- Helpers ---


def _failed(error: str) -> ApiResult:
    """Log and wrap a failure that produced no HTTP response at all."""
    logger.error("HTTP <- нет ответа: %s", error)
    return ApiResult(False, None, None, error)


def _error_message(payload: Any) -> str:
    """Turn a FastAPI error body into one readable line."""
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        # Pydantic validation errors: [{"loc": [...], "msg": "..."}, ...]
        lines = [
            f"{'.'.join(str(part) for part in item.get('loc', []))}: {item.get('msg', '')}"
            for item in detail
            if isinstance(item, dict)
        ]
        if lines:
            return "; ".join(lines)
    return _short(payload)


def _short(value: Any) -> str:
    """Render a body for the log: one line, truncated, console-readable."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())  # collapse newlines so one call is one log line
    if len(text) <= _MAX_LOGGED_BODY:
        return text
    return f"{text[:_MAX_LOGGED_BODY]}…(обрезано, всего {len(text)} символов)"
