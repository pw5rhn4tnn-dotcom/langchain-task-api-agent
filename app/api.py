"""FastAPI service: minimal task-management REST API with in-memory storage.

Four operations, no database:
    POST   /tasks           create a task
    GET    /tasks/{id}      read one task
    GET    /tasks           list tasks
    PATCH  /tasks/{id}      update task status

Task status is restricted to exactly three values: "new", "in_progress", "done";
the restriction is expressed as an Enum, so FastAPI/Pydantic rejects anything
else with 422 before the endpoint body runs.

Storage is a plain in-memory dict plus an integer id counter; data is lost on
restart. Nothing is written to disk. This module must not import LangChain: the
agent talks to this service over real HTTP, never in-process.

Run with:  uvicorn app.api:app --host 127.0.0.1 --port 8000
"""

from enum import Enum
from typing import Annotated

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, StringConstraints

app = FastAPI(
    title="Task API",
    description="Локальный REST API управления задачами (хранение в памяти процесса).",
    version="1.0.0",
)


class TaskStatus(str, Enum):
    """The only statuses a task may have."""

    NEW = "new"
    IN_PROGRESS = "in_progress"
    DONE = "done"


# Non-empty title: whitespace is stripped first, then the length check rejects
# both "" and "   ". No upper bound — nothing in the task needs one.
TaskTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Task(BaseModel):
    """A task as stored and returned by the API."""

    id: int
    title: TaskTitle
    status: TaskStatus


class TaskCreate(BaseModel):
    """Request body of POST /tasks. Status is not accepted: new tasks are `new`."""

    title: TaskTitle


class TaskStatusUpdate(BaseModel):
    """Request body of PATCH /tasks/{task_id}."""

    status: TaskStatus


# --- In-memory storage: process-local, lost on restart ---
_tasks: dict[int, Task] = {}
_last_id: int = 0


def _next_id() -> int:
    """Return the next positive integer id."""
    global _last_id
    _last_id += 1
    return _last_id


def _get_or_404(task_id: int) -> Task:
    """Return the task, or raise 404 with a readable JSON error."""
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Задача с id={task_id} не найдена",
        )
    return task


@app.post("/tasks", response_model=Task, status_code=status.HTTP_201_CREATED)
def create_task(payload: TaskCreate) -> Task:
    """Create a task with a server-generated id and status `new`."""
    task = Task(id=_next_id(), title=payload.title, status=TaskStatus.NEW)
    _tasks[task.id] = task
    return task


@app.get("/tasks", response_model=list[Task])
def list_tasks() -> list[Task]:
    """Return all tasks; an empty list when there are none."""
    return list(_tasks.values())


@app.get("/tasks/{task_id}", response_model=Task)
def get_task(task_id: int) -> Task:
    """Return one task by id, or 404 if it does not exist."""
    return _get_or_404(task_id)


@app.patch("/tasks/{task_id}", response_model=Task)
def update_task_status(task_id: int, payload: TaskStatusUpdate) -> Task:
    """Change the status of an existing task, or 404 if it does not exist."""
    task = _get_or_404(task_id)
    updated = task.model_copy(update={"status": payload.status})
    _tasks[task_id] = updated
    return updated
