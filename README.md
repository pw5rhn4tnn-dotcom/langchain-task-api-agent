# LangChain Task API Agent

## Описание

Минимальный AI-агент на LangChain — естественно-языковая обёртка над локальным
REST API управления задачами. Пользователь пишет запрос на русском языке
(«Создай задачу Подготовить отчёт»), агент распознаёт намерение, сам выбирает
подходящий инструмент (tool), инструмент выполняет **настоящий HTTP-запрос** к
отдельно запущенному FastAPI-сервису, а результат возвращается пользователю в
фиксированном формате из четырёх полей.

Всё работает локально: LLM запускается через Ollama на этой же машине, никаких
облачных провайдеров и никаких API-ключей проект не использует.

## Архитектура

```
Пользователь
  → CLI (main.py)
    → LangChain Agent (app/agent.py, create_agent)
      → Ollama / qwen3:8b        — локальная LLM: распознаёт намерение, выбирает tool
      → LangChain Tool (app/tools.py)
        → httpx (app/http_client.py)   — реальный HTTP-запрос по сети
          → FastAPI (app/api.py)       — отдельный процесс uvicorn, хранение в памяти
        ← Tool result (success / status_code / data / error)
      → Agent                    — видит результат как ToolMessage
    → структурированный ответ (structured_response → AgentResponse)
  → Status / Action / Data / Errors
```

Ключевое: `app/tools.py` и `app/http_client.py` **не импортируют** `app.api`.
Обращение к API идёт по сети через `httpx` на `API_BASE_URL`, а не вызовом
Python-функции внутри того же процесса. Ollama — это тоже локальный сервер
(`http://127.0.0.1:11434`), а не внешнее облачное API.

## Используемые технологии

| Технология | Роль в проекте |
|---|---|
| Python | Язык реализации |
| LangChain | Агент (`create_agent`), декоратор `@tool`, `response_format` |
| langchain-ollama | Интеграция с Ollama, класс `ChatOllama` |
| Ollama | Локальный сервер запуска LLM |
| qwen3:8b | Сама модель: распознавание намерения и tool calling |
| FastAPI | REST API управления задачами |
| HTTPX | Реальные HTTP-запросы из инструментов агента |
| Pydantic | Схемы API, контракт ответа агента, настройки (`pydantic-settings`) |

## Требования

- **Python 3.11+.** Все зависимости поддерживают 3.10+, но `main.py` использует
  `logging.getLevelNamesMapping()`, появившуюся в 3.11. Разработка и проверка
  велись на 3.14.6 (macOS), однако именно эта версия не требуется — подойдёт
  любая 3.11 и новее.
- **Установленный Ollama** — LLM запускается локально.
- **Локально скачанная модель `qwen3:8b`** (~5.2 GB на диске).
- API-ключи **не нужны**.

## Установка Ollama

Скачайте и установите Ollama с https://ollama.com (для macOS также доступно
`brew install ollama`).

Проверьте, что он установлен:

```bash
ollama --version
```

Скачайте модель (~5.2 GB, выполняется один раз):

```bash
ollama pull qwen3:8b
```

Убедитесь, что модель на месте:

```bash
ollama list
```

Сервер Ollama должен быть запущен. Приложение macOS запускает его само; если
Ollama установлен как CLI, запустите сервер в отдельном терминале:

```bash
ollama serve
```

## Установка Python-зависимостей

```bash
git clone <URL репозитория> && cd langchain-task-api-agent
```

```bash
python3 -m venv .venv
```

Активация виртуального окружения — macOS / Linux:

```bash
source .venv/bin/activate
```

Активация в Windows (PowerShell): `.venv\Scripts\Activate.ps1`

```bash
pip install -r requirements.txt
```

## Конфигурация

```bash
cp .env.example .env
```

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `OLLAMA_MODEL` | Локальная модель Ollama с поддержкой tool calling | `qwen3:8b` |
| `OLLAMA_BASE_URL` | Адрес локального сервера Ollama | `http://127.0.0.1:11434` |
| `API_BASE_URL` | Базовый адрес FastAPI-сервиса; должен совпадать с адресом uvicorn | `http://127.0.0.1:8000` |
| `HTTP_TIMEOUT` | Таймаут HTTP-запросов из инструментов, секунды | `10.0` |
| `LOG_LEVEL` | Уровень логирования: `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` |

Важно:

- **API keys не требуются** — ни одной переменной с ключом или токеном в проекте нет.
- Проект **полностью работает локально**: и LLM, и REST API поднимаются на этой машине.
- Файл `.env` добавлен в `.gitignore` и **не коммитится**. В репозитории есть
  только шаблон `.env.example`.
- Значения по умолчанию рабочие, поэтому проект запустится и без файла `.env`.

## Запуск API

Первый терминал — из корня репозитория, с активированным виртуальным окружением:

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Автодокументация FastAPI будет доступна на http://127.0.0.1:8000/docs.

## Запуск агента

Второй терминал — тоже из корня репозитория и с активированным виртуальным
окружением (сервер из предыдущего шага должен продолжать работать):

```bash
python main.py "Создай задачу Подготовить отчёт"
```

## Поддерживаемые операции API

| Метод | Endpoint | Назначение |
|---|---|---|
| `POST` | `/tasks` | Создать задачу; статус новой задачи всегда `new`, ID выдаёт сервер |
| `GET` | `/tasks` | Получить список всех задач (пустой список, если задач нет) |
| `GET` | `/tasks/{task_id}` | Получить одну задачу по ID; `404`, если её нет |
| `PATCH` | `/tasks/{task_id}` | Изменить статус существующей задачи; `404`, если её нет |

## LangChain tools

| Tool | Назначение | HTTP method | Endpoint |
|---|---|---|---|
| `create_task` | Создать задачу с указанным заголовком | `POST` | `/tasks` |
| `get_task` | Получить задачу по числовому ID | `GET` | `/tasks/{task_id}` |
| `list_tasks` | Получить список всех задач | `GET` | `/tasks` |
| `update_task_status` | Изменить статус существующей задачи | `PATCH` | `/tasks/{task_id}` |

## Допустимые статусы

- `new`
- `in_progress`
- `done`

Агент переводит русские формулировки в эти значения: «новая» → `new`,
«в работе» / «выполняется» → `in_progress`, «выполнена» / «завершена» → `done`.

## Контракт ответа

Ответ агента всегда состоит ровно из четырёх строк:

```
Status: success | error
Action: <действие>
Data: <данные или null>
Errors: <ошибка или null>
```

| Поле | Значение |
|---|---|
| `Status` | `success` — инструмент вызван и вернул `success=true`; во всех остальных случаях `error` |
| `Action` | Имя использованного инструмента либо краткое описание запрошенного действия, если инструмент не вызывался |
| `Data` | Фактические данные из результата инструмента, либо `null` |
| `Errors` | Описание причины ошибки, либо `null` |

Фактический пример успешного ответа (реальный вывод команды
`python main.py "Создай задачу Подготовить отчёт"`):

```
Status: success
Action: create_task
Data: {"id": 1, "title": "Подготовить отчёт", "status": "new"}
Errors: null
```

Требования к формату продублированы в системном промпте — см.
[prompts/system.md](prompts/system.md), раздел «Контракт финального ответа».

## Примеры запросов

```bash
python main.py "Создай задачу Подготовить отчёт"
```

```bash
python main.py "Покажи все задачи"
```

```bash
python main.py "Покажи задачу номер 1"
```

```bash
python main.py "Отметь задачу номер 1 выполненной"
```

```bash
python main.py "Покажи задачу номер 999"
```

```bash
python main.py "Удали задачу номер 1"
```

Последние два запроса — негативные сценарии: несуществующий ID (`404` от API) и
неподдерживаемая операция (инструмент не вызывается вовсе). Оба возвращают
`Status: error`.

## Ограничения

- Данные хранятся **только в памяти процесса** FastAPI. Базы данных нет.
- После рестарта `uvicorn` все задачи теряются, нумерация ID начинается заново.
- **Удаление задач не поддерживается** — соответствующего endpoint и tool нет.
- **Изменение заголовка существующей задачи не поддерживается**: `PATCH` меняет
  только статус.
- Требуется **локально работающий Ollama** со скачанной моделью; без него агент
  вернёт `Status: error` с понятным объяснением.

## Безопасность

- Проект **не требует никаких API keys** — LLM локальная.
- `.env` **игнорируется Git** (см. `.gitignore`), в индексе Git его нет.
- **Секретов в репозитории нет.** `app/http_client.py` не отправляет
  аутентификационных заголовков, поэтому в логи секрет попасть не может.

## Доказательства выполнения критериев

Диапазоны строк актуальны для текущего состояния репозитория.

| Критерий | Файл | Строки | Подтверждение |
|---|---|---|---|
| Объявлен LangChain tool | [app/tools.py](app/tools.py) | 46–57 | `@tool def create_task(title: str)` — декоратор `@tool` из `langchain_core.tools` |
| Все четыре tools | [app/tools.py](app/tools.py) | 46–97 | `create_task` 46–57, `get_task` 60–71, `list_tasks` 74–82, `update_task_status` 85–97 |
| Реальный HTTP-вызов через httpx | [app/http_client.py](app/http_client.py) | 65–96 | `request()`: `get_client().request(method, path, json=json_body)` на строке 75 — вызов по сети на `API_BASE_URL` |
| Логирование результата tool | [app/tools.py](app/tools.py) | 100–112 | `logger.info("TOOL %s result=%s", ...)` на строке 111 |
| Логирование HTTP-запроса/ответа (DEBUG) | [app/http_client.py](app/http_client.py) | 67–72, 91 | `HTTP -> ...` и `HTTP <- ...` |
| Вызов `create_agent` | [app/agent.py](app/agent.py) | 143–153 | `agent = create_agent(...)` на строке 146; импорт — строка 35 |
| Подключение tools к агенту | [app/agent.py](app/agent.py) | 48, 148 | `TOOLS = [create_task, get_task, list_tasks, update_task_status]` (48), `tools=TOOLS` (148) |
| `response_format` | [app/agent.py](app/agent.py) | 150 | `response_format=AgentResponse` |
| Чтение `structured_response` | [app/agent.py](app/agent.py) | 164–173 | `structured = result.get("structured_response")` на строке 166 |
| System prompt | [prompts/system.md](prompts/system.md) | 1–122 | Полный текст промпта; загрузка — [app/agent.py:97–106](app/agent.py), подключение — `system_prompt=load_system_prompt()` ([app/agent.py:149](app/agent.py)) |
| Контракт ответа (модель) | [app/agent.py](app/agent.py) | 67–94 | `class AgentResponse` с полями `status`, `action`, `data`, `errors` |
| Контракт ответа (вывод) | [main.py](main.py) | 87–92 | `print_contract()` печатает `Status` / `Action` / `Data` / `Errors` |
| Контракт ответа (промпт) | [prompts/system.md](prompts/system.md) | 95–122 | Раздел «Контракт финального ответа» |
| CLI-вызов агента | [main.py](main.py) | 95–128 | `response = run(user_request)` на строке 108; печать контракта — 125–127 |

## Документы

- [REPORT.md](REPORT.md) — отчёт: используемая LLM, API, проверочные запросы,
  фактические результаты и фрагменты реальных логов
- [PROMPTS.md](PROMPTS.md) — использованные промпты
- [prompts/system.md](prompts/system.md) — системный промпт (источник истины)
</content>
</invoke>
