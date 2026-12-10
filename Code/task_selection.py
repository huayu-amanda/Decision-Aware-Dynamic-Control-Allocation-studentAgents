"""
演示用题目选择模块。

输入候选题、学生扩展画像和可选题目状态，输出一个选定题目及选择理由。
这里的题库字段均为原型数据，不表示真实题目难度或先修关系。
"""

from typing import Iterable


def knowledge_profile_for_task(simulation, true_concept: str):
    target = str(true_concept).strip().lower()
    for item in getattr(simulation, "knowledge", ()):
        if item.concept_name.strip().lower() == target:
            return item
    return None


def choose_task(
    simulation,
    eligible_tasks: list[dict],
    constrained_ids: Iterable[str] | None = None,
) -> dict:
    constrained = set(str(item) for item in (constrained_ids or []))
    candidates = [
        task for task in eligible_tasks
        if not constrained or str(task["id"]) in constrained
    ]
    if not candidates:
        return {"task": None, "reason": "没有可供选择的候选题。"}

    selection = simulation.task_selection

    if selection.preference == "practice_weak_topics":
        scored = []
        for task in candidates:
            knowledge = knowledge_profile_for_task(
                simulation,
                task.get("concept", ""),
            )

            if knowledge is None:
                score = 0.0
            elif knowledge.attempts == 0:
                score = 1.0
            else:
                score = 1.0 - knowledge.correct_rate

            scored.append((score, task))

        task = max(scored, key=lambda pair: (pair[0], pair[1]["foundational"]))[1]
        return {
            "task": task,
            "reason": "优先选择薄弱知识点且满足当前候选范围的题目。",
        }

    if selection.preference == "prefer_challenge":
        task = max(
            candidates,
            key=lambda item: (
                item.get("difficulty", "medium") == "challenge",
                item.get("difficulty", "medium") == "medium",
                item.get("difficulty_rank", 1),
            ),
        )
        return {
            "task": task,
            "reason": "学生倾向选择较高难度的题目。",
        }

    return {
        "task": candidates[0],
        "reason": "使用默认的候选第一题选择规则。",
    }
