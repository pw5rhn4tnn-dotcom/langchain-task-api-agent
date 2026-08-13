"""LangChain tools exposed to the agent.

Four tools, one per endpoint of the task API:
    create_task           POST   /tasks
    get_task              GET    /tasks/{id}
    list_tasks            GET    /tasks
    update_task_status    PATCH  /tasks/{id}

Declared with @tool from langchain_core.tools (the current LangChain 1.x API,
also re-exported as langchain.tools.tool). The docstring of each function is
what the agent reads to decide when to call it, so it describes the intent, not
the implementation.

Every tool delegates to app.http_client, so each invocation performs a real HTTP
request to the separately running uvicorn process. This module never imports
app.api.

All four return the same structure, so the agent can handle them uniformly:

    {"success": bool, "action": str, "status_code": int | None,
     "data": <API body> | None, "error": str | None}

The result of every call is logged at INFO as `TOOL <action> result={...}`, so an
ordinary run shows which tool ran and what the API answered. The per-request
`HTTP -> / HTTP <-` lines stay at DEBUG in app.http_client.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from langchain_core.tools import tool

from app import http_client
from app.http_client import ApiResult

logger = logging.getLogger(__name__)

#: The only statuses the API accepts; mirrors app.api.TaskStatus, declared here
#: separately so the tools stay decoupled from the service implementation.
TaskStatus = Literal["new", "in_progress", "done"]


@tool
def create_task(title: str) -> dict[str, Any]:
    """Создать новую задачу с указанным заголовком.

    Используй, когда пользователь просит создать, добавить или завести задачу.
    Статус новой задачи всегда `new`; задать другой статус при создании нельзя —
    для этого есть отдельный инструмент update_task_status.

    Args:
        title: заголовок задачи, непустая строка (например «Подготовить отчёт»).
    """
    return _result("create_task", http_client.create_task(title))


@tool
def get_task(task_id: int) -> dict[str, Any]:
    """Получить одну задачу по её числовому идентификатору.

    Используй, когда пользователь спрашивает о конкретной задаче и называет её
    ID. Если задачи с таким ID нет, инструмент вернёт success=false и
    status_code=404 — это нормальный ответ, а не сбой.

    Args:
        task_id: идентификатор задачи, целое положительное число.
    """
    return _result("get_task", http_client.get_task(task_id))


@tool
def list_tasks() -> dict[str, Any]:
    """Получить список всех существующих задач.

    Используй, когда пользователь просит показать задачи, список дел или хочет
    узнать, что уже заведено. Параметров нет. Пустой список означает, что задач
    нет — это успешный ответ.
    """
    return _result("list_tasks", http_client.list_tasks())


@tool
def update_task_status(task_id: int, status: TaskStatus) -> dict[str, Any]:
    """Изменить статус существующей задачи.

    Используй, когда пользователь просит отметить задачу выполненной, взять её в
    работу или вернуть в исходное состояние. Меняется только статус; заголовок
    задачи этим инструментом изменить нельзя.

    Args:
        task_id: идентификатор задачи, целое положительное число.
        status: новый статус — ровно одно из значений `new`, `in_progress`, `done`.
    """
    return _result("update_task_status", http_client.update_task_status(task_id, status))


def _result(action: str, api_result: ApiResult) -> dict[str, Any]:
    """Map an ApiResult onto the shared tool contract and log it."""
    result = {
        "success": api_result.success,
        "action": action,
        "status_code": api_result.status_code,
        "data": api_result.data,
        "error": api_result.error,
    }
    # INFO, not DEBUG: the fact and the outcome of every real tool call must be
    # visible during an ordinary run, without turning on low-level HTTP tracing.
    logger.info("TOOL %s result=%s", action, json.dumps(result, ensure_ascii=False))
    return result
