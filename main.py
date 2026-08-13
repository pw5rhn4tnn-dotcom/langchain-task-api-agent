"""CLI entry point — the primary way to run the project.

    python main.py "создай задачу Подготовить отчёт"

The CLI takes exactly the user's natural-language request, configures logging,
runs it once through the LangChain agent and prints the fixed four-field
contract:

    Status: success | error
    Action: ...
    Data: ...
    Errors: ...

Every business call to the task API happens inside a LangChain tool: this module
performs no HTTP request of its own, and in particular no health-check preflight.
When the API is down, the tool itself reports a structured connection error.

Expected infrastructure failures (a stopped Ollama server, an unpulled model, a
task API that is down, a missing structured response) are printed as a
contract-shaped error with a readable reason, not as a raw traceback; the
traceback is available by running with LOG_LEVEL=DEBUG.

The LLM is local, so the project needs no API key and holds no secret at all.
"""

from __future__ import annotations

import json
import logging
import sys

from app.config import get_settings

USAGE = 'Использование: python main.py "текст запроса"'


def configure_logging() -> None:
    """Set up console logging from Settings.log_level.

    At LOG_LEVEL=INFO the console shows `TOOL <action> result=...`, i.e. the fact
    and the outcome of every real tool call. Third-party loggers are capped so
    they cannot flood the console with low-level tracing.
    """
    settings = get_settings()
    level = logging.getLevelNamesMapping().get(settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # httpcore emits per-socket trace at DEBUG; nothing there is worth the noise.
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # httpx logs one useful line per request at INFO; keep it, drop its DEBUG.
    # This is what shows the task API status (`... "HTTP/1.1 201 Created"`), and
    # also every /api/chat call the Ollama client makes.
    logging.getLogger("httpx").setLevel(max(level, logging.INFO))


def read_request(argv: list[str]) -> str:
    """Return the single request argument, or raise ValueError with a hint."""
    args = argv[1:]

    if not args:
        raise ValueError(f"Не передан текст запроса. {USAGE}")
    if len(args) > 1:
        raise ValueError(
            f"Ожидается ровно один аргумент, получено {len(args)}. "
            f"Возьмите запрос в кавычки. {USAGE}"
        )
    if not args[0].strip():
        raise ValueError(f"Текст запроса пуст. {USAGE}")

    return args[0]


def render_data(data: object) -> str:
    """Render the `Data` field as readable JSON, keeping Cyrillic as-is."""
    if data is None:
        return "null"
    # A list of tasks is easier to read one task per line; a single task fits one.
    indent = 2 if isinstance(data, list) else None
    return json.dumps(data, ensure_ascii=False, indent=indent)


def print_contract(status: str, action: str, data: object, errors: str | None) -> None:
    """Print the four contract lines to stdout."""
    print(f"Status: {status}")
    print(f"Action: {action}")
    print(f"Data: {render_data(data)}")
    print(f"Errors: {errors if errors is not None else 'null'}")


def main() -> int:
    configure_logging()

    try:
        user_request = read_request(sys.argv)
    except ValueError as exc:
        print_contract("error", "разбор аргументов командной строки", None, str(exc))
        return 2

    # Imported here so a usage error does not pay for loading LangChain.
    from app.agent import AgentError, run

    try:
        response = run(user_request)
    except AgentError as exc:
        print_contract("error", "запуск агента", None, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 - one readable line instead of a traceback
        logging.getLogger(__name__).debug("Необработанная ошибка", exc_info=True)
        print_contract(
            "error",
            "запуск агента",
            None,
            f"Сбой при обращении к локальной модели Ollama или в агенте: "
            f"{type(exc).__name__}: {exc}",
        )
        return 1

    # model_dump() turns the nested task model(s) into plain dicts for rendering.
    contract = response.model_dump()
    print_contract(
        contract["status"], contract["action"], contract["data"], contract["errors"]
    )
    return 0 if response.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
