"""Agent assembly and the fixed response contract.

The agent is built with ``langchain.agents.create_agent`` (the current LangChain
1.x API — no AgentExecutor, no initialize_agent, no LLMChain, no
langchain-classic). It gets:

* the chat model from ``langchain_ollama.ChatOllama``, i.e. a local model served
  by Ollama and named by Settings.ollama_model — no cloud provider, no API key;
* the four tools from :mod:`app.tools`;
* ``system_prompt`` read from ``prompts/system.md``, which is the only place the
  prompt text lives;
* ``response_format=AgentResponse``, so the final answer comes back through the
  built-in structured-output mechanism as ``result["structured_response"]``.

``reasoning`` is deliberately left unset. qwen3 is a thinking model, and passing
``reasoning=False`` does not stop it from thinking — it only stops Ollama from
separating the thoughts, so the chain-of-thought ends up inside ``content``. With
the parameter omitted, Ollama keeps thinking out of ``content``.

This module never calls the task API itself and never imports :mod:`app.api`.
The API result reaches the model only as a real ToolMessage produced by the agent
loop:

    user -> LLM -> LangChain picks a tool -> tool -> httpx -> FastAPI
         -> tool result -> ToolMessage -> LLM -> structured_response
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from app.config import get_settings
from app.tools import create_task, get_task, list_tasks, update_task_status

logger = logging.getLogger(__name__)

#: The system prompt lives in Markdown, next to the code but outside of it.
SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "system.md"

#: The four tools the agent may use. The model, not this module, picks among them.
TOOLS = [create_task, get_task, list_tasks, update_task_status]


class AgentError(RuntimeError):
    """An expected infrastructure failure, reportable without a traceback.

    Raised for missing configuration and for a missing structured response, so
    the CLI can render it as `Status: error` instead of crashing.
    """


class TaskData(BaseModel):
    """A task exactly as the API returns it. Keeps `Data` from growing fields."""

    id: int
    title: str
    status: Literal["new", "in_progress", "done"]


class AgentResponse(BaseModel):
    """The fixed four-field contract of the final answer.

    Python fields are snake_case; the external contract is rendered by the CLI as
    `Status` / `Action` / `Data` / `Errors`.
    """

    status: Literal["success", "error"] = Field(
        description="success — если инструмент вернул success=true; иначе error.",
    )
    action: str = Field(
        description=(
            "Название использованного инструмента (create_task, get_task, "
            "list_tasks, update_task_status) либо краткое описание запрошенного "
            "действия, если инструмент не вызывался."
        ),
    )
    data: TaskData | list[TaskData] | None = Field(
        default=None,
        description=(
            "Фактическое содержимое поля data из результата инструмента: одна "
            "задача, список задач или null при ошибке."
        ),
    )
    errors: str | None = Field(
        default=None,
        description="Понятное описание причины ошибки, либо null при успехе.",
    )


def load_system_prompt() -> str:
    """Read the system prompt from prompts/system.md."""
    try:
        prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise AgentError(f"Не удалось прочитать системный промпт {SYSTEM_PROMPT_PATH}: {exc}") from exc

    if not prompt.strip():
        raise AgentError(f"Системный промпт {SYSTEM_PROMPT_PATH} пуст.")
    return prompt


def build_model() -> ChatOllama:
    """Create the local chat model from settings.

    ``validate_model_on_init`` asks Ollama up front whether the model is present,
    so a stopped server or an unpulled model is reported as one readable line
    instead of failing later inside the agent loop.
    """
    settings = get_settings()

    if not settings.ollama_model:
        raise AgentError(
            "Не задан OLLAMA_MODEL. Укажите в .env локальную модель Ollama с "
            "поддержкой tool calling, например qwen3:8b."
        )

    logger.debug(
        "Модель Ollama: %s (%s)", settings.ollama_model, settings.ollama_base_url
    )
    try:
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            # Deterministic tool routing; the task is dispatch, not creative text.
            temperature=0,
            validate_model_on_init=True,
        )
    except Exception as exc:
        raise AgentError(
            f"Не удалось использовать модель «{settings.ollama_model}» через Ollama "
            f"на {settings.ollama_base_url}: {exc}. Проверьте, что сервер запущен "
            f"(ollama serve) и модель скачана (ollama pull {settings.ollama_model})."
        ) from exc


@lru_cache(maxsize=1)
def build_agent():
    """Build the agent: model + four tools + Markdown prompt + response_format."""
    agent = create_agent(
        model=build_model(),
        tools=TOOLS,
        system_prompt=load_system_prompt(),
        response_format=AgentResponse,
    )
    logger.debug("Агент создан, инструментов подключено: %s", len(TOOLS))
    return agent


def run(user_request: str) -> AgentResponse:
    """Run one natural-language request through the agent loop.

    Returns the structured response produced by the model after it has seen the
    real ToolMessage. Raises AgentError if no structured response came back.
    """
    logger.debug("Запрос пользователя: %s", user_request)

    result = build_agent().invoke({"messages": [{"role": "user", "content": user_request}]})

    structured = result.get("structured_response")
    if not isinstance(structured, AgentResponse):
        raise AgentError(
            "Модель не вернула структурированный ответ (structured_response), "
            f"получено: {type(structured).__name__}. Проверьте, что модель "
            f"{get_settings().ollama_model} поддерживает tool calling."
        )
    return structured
