"""Load the original programming task data source used by the pilot."""

from pathlib import Path
from typing import Any

try:
    from .utils import load_json
except ImportError:
    from utils import load_json


DEFAULT_TASK_SOURCE = (
    Path(__file__).resolve().parent.parent
    / "datasource"
    / "tasks1.json"
)


def load_task_source(path: str | Path | None = None) -> dict[str, Any]:
    source_path = Path(path) if path is not None else DEFAULT_TASK_SOURCE
    data = load_json(source_path)

    if not isinstance(data.get("tasks"), list):
        raise ValueError("Task source must contain a 'tasks' JSON array.")

    seen = set()
    for task in data["tasks"]:
        task_id = task.get("task_id")
        if not task_id:
            raise ValueError("Every task must have a task_id.")
        if task_id in seen:
            raise ValueError(f"Duplicate task_id: {task_id}")
        seen.add(task_id)

        if not task.get("primary_kcs"):
            raise ValueError(f"Task {task_id} must contain primary_kcs.")

    return data
