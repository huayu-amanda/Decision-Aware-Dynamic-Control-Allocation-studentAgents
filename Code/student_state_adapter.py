"""
将模拟学生 Agent 的输出转换为 Dynamic Control Policy 可使用的状态。

这是研究原型，不应把这些简单规则包装成真实能力诊断。
"""

from typing import Iterable


def derive_mastery_from_agent_output(history: list[dict]) -> str:
    """根据最近三步的 Agent Task 1/4 与真实分数修正衍生掌握状态。"""
    recent = history[-3:]
    if not recent:
        return "unknown"

    scores = []
    for item in recent:
        actual = int(item["outcome"])
        task4 = str(item.get("agent_task4", "")).lower()
        task1 = str(item.get("agent_task1", "")).lower()

        # 有实际分数时用于简单表现估计；Task 1/4 增加观测一致性。
        signal = actual
        if task1 in ("yes", "no"):
            signal = round((signal + (1 if task1 == "yes" else 0)) / 2)
        if task4 in ("yes", "no"):
            signal = round((signal + (1 if task4 == "yes" else 0)) / 2)
        scores.append(signal)

    rate = sum(scores) / len(scores)
    if rate >= 0.67:
        return "strong"
    if rate <= 0.33:
        return "limited"
    return "unknown"


def derive_uncertainty_from_agent_output(history: list[dict]) -> str:
    """Agent 对问题是否答对给出明确判断时降低不确定性。"""
    recent = history[-3:] if len(history) >= 3 else history
    if len(recent) < 3:
        return "high"

    task4_count = sum(
        1
        for item in recent
        if str(item.get("agent_task4", "")).lower() in ("yes", "no")
    )
    return "low" if task4_count >= 3 else "unknown"


def derive_selection_quality_from_agent_output(
    history: list[dict],
    profile: object,
) -> str:
    """根据最新选题是否与 Agent 知识识别、尝试意图一致估计选题质量。"""
    if not history:
        return "unknown"

    item = history[-1]
    task1 = str(item.get("agent_task1", "")).lower()
    task2 = str(item.get("agent_task2", ""))
    true_concept = str(item.get("true_concept", ""))

    if task1 not in ("yes", "no"):
        return "unknown"

    concept_matched = bool(task2) and task2.lower() == true_concept.lower()

    if task1 == "yes" and concept_matched:
        return "good"
    if task1 == "no":
        return "poor"
    return "unknown"


def derive_reported_confidence(
    agent_task4: str,
    simulation: object,
) -> float:
    """把 Agent Task 4 的二元预测映射为演示用的连续信心。"""
    task4 = str(agent_task4).lower()
    tendency = getattr(
        getattr(simulation, "confidence", None),
        "tendency",
        "unknown",
    )

    if task4 == "yes":
        base = 0.80
    elif task4 == "no":
        base = 0.20
    else:
        base = 0.50

    if tendency == "overestimate":
        confidence = min(1.0, base + 0.10)
    elif tendency == "underestimate":
        confidence = max(0.0, base - 0.10)
    else:
        confidence = base

    return round(confidence, 2)


def derive_alignment_placeholder() -> str:
    """Pilot 阶段保留 unknown，后续按校准规则更新。"""
    return "unknown"
