"""加载并合并 datasource 下的 Python 编程题库。"""

from pathlib import Path
import json


DEFAULT_PYTHON_TASK_FILES = (
    "python_variables_tasks.json",
    "python_conditionals_tasks.json",
    "python_loops_tasks.json",
    "python_lists_tasks.json",
    "python_strings_tasks.json",
    "python_functions_tasks.json",
    "python_dictionaries_tasks.json",
)


def load_python_tasks(source_dir: str | Path) -> list[dict]:
    source_dir = Path(source_dir)
    test_cases_path = source_dir / "python_test_cases.json"
    test_cases_data = json.loads(test_cases_path.read_text(encoding="utf-8"))
    test_cases_by_id = test_cases_data.get("test_cases", {})
    tasks = []

    for filename in DEFAULT_PYTHON_TASK_FILES:
        path = source_dir / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        kc_name = data["kc_name"]

        for question in data["questions"]:
            task = dict(question)
            task["domain"] = "Python programming"
            task["kc_name"] = kc_name
            task["provided_code"] = None
            task["test_cases"] = test_cases_by_id.get(task["id"], [])
            tasks.append(task)

    seen = set()
    for task in tasks:
        task_id = task["id"]
        if task_id in seen:
            raise ValueError(f"Duplicate Python task id: {task_id}")
        seen.add(task_id)

        if not task.get("primary_kcs"):
            raise ValueError(f"Task {task_id} must contain primary_kcs")

        if "difficulty_rank" not in task:
            raise ValueError(f"Task {task_id} must contain difficulty_rank")
        if "foundational" not in task:
            raise ValueError(f"Task {task_id} must contain foundational")
        if not task.get("test_cases"):
            raise ValueError(f"Task {task_id} must contain at least one test case")

    return tasks
