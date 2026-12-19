"""
独立测试版：动态控制分配 policy。

注意：
1. 学生状态和候选题均为人工构造。
2. 候选题假定已经过先修条件和可用性筛选。
3. 此文件不连接 A/B 模拟器，也不调用 LLM。
"""

from confidence_signals import calculate_confidence_signal

def _allocate_control(state: dict, eligible_tasks: list[dict]) -> dict:
    """
    根据人工构造的学生状态和已筛选候选题，返回控制分配结果。

    state 字段：
        mastery: "low" / "medium" / "high" / "unknown"
        uncertainty: "low" / "high" / "unknown"
        alignment: "aligned" / "misaligned" / "unknown"
        selection_quality: "good" / "poor" / "unknown"

    每道候选题包含：
        id: 题目编号
        foundational: 是否为基础题
    """

    # 规则 1：没有可选题，不做分配
    if not eligible_tasks:
        return {
            "control": "no_allocation",
            "support": None,
            "task_ids": [],
            "reason": "没有可用候选题，需要检查题库或筛选条件。",
        }

    # 规则 2：只有一题，系统直接分配
    if len(eligible_tasks) == 1:
        return {
            "control": "ai_control",
            "support": None,
            "task_ids": [eligible_tasks[0]["id"]],
            "reason": "目前只有一道可用候选题。",
        }

    mastery = state.get("mastery", "unknown")
    uncertainty = state.get("uncertainty", "unknown")
    alignment = state.get("alignment", "unknown")
    selection_quality = state.get("selection_quality", "unknown")

    # 证据不足或冲突时使用的保守默认方案
    shared_fallback = {
        "control": "shared_control",
        "support": None,
        "task_ids": [task["id"] for task in eligible_tasks],
        "reason": "证据不足或尚不满足其他规则，提供共享选择。",
    }

    # 规则 3：模型不确定性高或未知，不作强判断
    if uncertainty != "low":
        return shared_fallback

    # 规则 4：已有较充分证据显示信心与表现不一致
    if alignment == "misaligned":
        return {
            "control": "shared_control",
            "support": "calibration_support",
            "task_ids": [task["id"] for task in eligible_tasks],
            "reason": "信心与表现存在不一致，提供信心校准支持。",
        }

    # 规则 5：知识偏弱、选题表现良好，提供基础题范围内的选择
    if (
        mastery == "low"
        and alignment in ("aligned", "unknown")
        and selection_quality == "good"
    ):
        foundational_tasks = [
            task for task in eligible_tasks
            if task.get("foundational") is True
        ]

        # 至少有两道基础题，才提供基础题共享选择
        if len(foundational_tasks) >= 2:
            return {
                "control": "shared_control",
                "support": "guided_autonomy",
                "task_ids": [
                    task["id"] for task in foundational_tasks
                ],
                "reason": (
                    "掌握度偏弱，但近期选题表现良好；"
                    "提供基础题范围内的自主选择。"
                    "信心未知时不判断其是否校准。"
                ),
            }

        return shared_fallback

    # 规则 6：掌握度中等时，维持共享控制并保留一定自主性。
    if (
        mastery == "medium"
        and alignment in ("aligned", "unknown")
        and selection_quality == "good"
    ):
        return {
            "control": "shared_control",
            "support": "guided_autonomy",
            "task_ids": [task["id"] for task in eligible_tasks],
            "reason": (
                "掌握度中等，允许在受限候选集中自主选择；"
                "继续观察后续证据再决定是否放宽到完全 learner-led。"
            ),
        }

    # 规则 7：其他证据良好时，信心未知不阻止更广范围的选择
    if (
        mastery == "high"
        and alignment in ("aligned", "unknown")
        and selection_quality == "good"
    ):
        return {
            "control": "learner_led",
            "support": None,
            "task_ids": [task["id"] for task in eligible_tasks],
            "reason": (
                "知识和近期选题证据支持更广范围的选择；"
                "信心未知时不将其视为校准良好或不好。"
            ),
        }

    return shared_fallback

def allocate_control(
    state: dict,
    eligible_tasks: list[dict],
    confidence_records: list[tuple[float, int]] | None = None,
    step: int = 1,
) -> dict:
    """
    执行控制分配，并可选地处理已有信心记录。

    confidence_records 为 None：
        沿用原来的人工状态测试。

    confidence_records 为列表：
        根据记录计算信心信号，暂时将 alignment 设为 unknown。
        空列表 [] 表示目前还没有信心记录。

    step：当前练习步数，从 1 开始。
    """
    if step < 1:
        raise ValueError("step 必须从 1 开始。")

    # 没有提供记录时，保持原有测试方式不变。
    if confidence_records is None:
        return _allocate_control(state, eligible_tasks)

    signal = calculate_confidence_signal(confidence_records)

    # 使用计算结果，不直接读取人工设置的 alignment。
    # 当前计算模块会将 alignment 保持为 unknown。
    policy_state = dict(state)
    policy_state["alignment"] = signal["alignment"]

    decision = _allocate_control(policy_state, eligible_tasks)

    # 暂定在第 1、3、5……题答题前询问信心。
    # 没有可用题目时，不安排询问。
    ask_confidence = bool(eligible_tasks) and step % 2 == 1

    decision["confidence_signal"] = signal
    decision["confidence_support"] = {
        "ask_before_answer": ask_confidence,
        "neutral_feedback_if_reported": ask_confidence,
        "reason": (
            "记录不足 8 条，不判断校准；按预定时点收集信心。"
            if signal["count"] < 8
            else "校准分类规则尚未确定；继续按预定时点收集信心。"
        ),
    }

    return decision

def run_tests() -> None:
    # 人工构造的候选题：
    # 仅为测试方便，假定这些题已经通过先修和可用性筛选。
    tasks = [
        {"id": "T1", "foundational": True},
        {"id": "T2", "foundational": True},
        {"id": "T3", "foundational": False},
        {"id": "T4", "foundational": False},
    ]

    cases = [
        {
            "name": "没有候选题",
            "state": {},
            "tasks": [],
            "expected_control": "no_allocation",
            "expected_support": None,
        },
        {
            "name": "只有一道候选题",
            "state": {},
            "tasks": tasks[:1],
            "expected_control": "ai_control",
            "expected_support": None,
        },
        {
            "name": "证据不足",
            "state": {
                "mastery": "unknown",
                "uncertainty": "high",
                "alignment": "unknown",
                "selection_quality": "unknown",
            },
            "tasks": tasks,
            "expected_control": "shared_control",
            "expected_support": None,
        },
        {
            "name": "信心与表现不一致",
            "state": {
                "mastery": "high",
                "uncertainty": "low",
                "alignment": "misaligned",
                "selection_quality": "good",
            },
            "tasks": tasks,
            "expected_control": "shared_control",
            "expected_support": "calibration_support",
        },
        {
            "name": "掌握度偏弱但选题表现良好",
            "state": {
                "mastery": "low",
                "uncertainty": "low",
                "alignment": "aligned",
                "selection_quality": "good",
            },
            "tasks": tasks,
            "expected_control": "shared_control",
            "expected_support": "guided_autonomy",
        },
        {
            "name": "掌握度高时支持更广范围选择",
            "state": {
                "mastery": "high",
                "uncertainty": "low",
                "alignment": "aligned",
                "selection_quality": "good",
            },
            "tasks": tasks,
            "expected_control": "learner_led",
            "expected_support": None,
        },
    ]

    for case in cases:
        result = allocate_control(case["state"], case["tasks"])

        assert result["control"] == case["expected_control"], (
            f"{case['name']}：控制方式不符合预期"
        )
        assert result["support"] == case["expected_support"], (
            f"{case['name']}：支持方式不符合预期"
        )

        print(f"\n测试：{case['name']}")
        print(f"  控制方式：{result['control']}")
        print(f"  支持方式：{result['support']}")
        print(f"  题目：{result['task_ids']}")
        print(f"  理由：{result['reason']}")

    # 测试：只有 3 条信心记录
    result = allocate_control(
        state={
            "mastery": "high",
            "uncertainty": "low",
            "selection_quality": "good",
        },
        eligible_tasks=tasks,
        confidence_records=[(0.8, 1), (0.9, 0), (0.7, 1)],
        step=1,
    )

    assert result["confidence_signal"]["count"] == 3
    assert result["confidence_signal"]["alignment"] == "unknown"
    assert result["confidence_support"]["ask_before_answer"] is True
    assert result["control"] == "learner_led"

    print("\n测试：不足 8 条信心记录")
    print("  使用记录数：", result["confidence_signal"]["count"])
    print("  alignment：", result["confidence_signal"]["alignment"])
    print("  答题前询问信心：", result["confidence_support"]["ask_before_answer"])
    print("  控制方式：", result["control"])
    print("  信心支持：", result["confidence_support"]["reason"])


    test_state = {
        "mastery": "high",
        "uncertainty": "low",
        "selection_quality": "good",
    }

    # 第 2 题不在暂定的信心收集时点
    result = allocate_control(
        state=test_state,
        eligible_tasks=tasks,
        confidence_records=[(0.8, 1)],
        step=2,
    )
    assert result["confidence_signal"]["alignment"] == "unknown"
    assert result["confidence_support"]["ask_before_answer"] is False
    print("\n测试：第 2 题不询问信心——通过")

    # 没有候选题时，不安排询问
    result = allocate_control(
        state=test_state,
        eligible_tasks=[],
        confidence_records=[],
        step=1,
    )
    assert result["control"] == "no_allocation"
    assert result["confidence_signal"]["count"] == 0
    assert result["confidence_support"]["ask_before_answer"] is False
    print("测试：没有候选题时不询问信心——通过")

    # 达到 8 条记录后，目前仍不自动分类
    result = allocate_control(
        state=test_state,
        eligible_tasks=tasks,
        confidence_records=[(0.9, 0)] * 8,
        step=1,
    )
    assert result["confidence_signal"]["count"] == 8
    assert result["confidence_signal"]["alignment"] == "unknown"
    assert result["confidence_support"]["ask_before_answer"] is True
    print("测试：达到 8 条仍不自动判断校准——通过")

    # 掌握度偏弱、信心未知，但近期选题表现良好
    result = allocate_control(
        state={
            "mastery": "low",
            "uncertainty": "low",
            "selection_quality": "good",
        },
        eligible_tasks=tasks,
        confidence_records=[(0.8, 1)] * 3,
        step=1,
    )

    assert result["confidence_signal"]["alignment"] == "unknown"
    assert result["control"] == "shared_control"
    assert result["support"] == "guided_autonomy"
    assert result["task_ids"] == ["T1", "T2"]

    print("\n测试：掌握度偏弱、信心未知时提供基础题选择——通过")


    print("\n全部测试通过。")


def run_mock_simulation() -> None:
    """
    不依赖真实数据的多步接线测试。

    注意：
    1. 题目、信心和答题结果均为人工设定。
    2. 候选题假定已经过筛选，不实现真实题库筛选。
    3. 学生总是选择 policy 提供的第一道题，
       仅用于测试流程，不代表真实学生行为。
    4. 不接入原模拟器，也不比较不同 policy 的效果。
    """

    # 人工构造的候选题
    remaining_tasks = [
        {"id": "M1", "foundational": True},
        {"id": "M2", "foundational": True},
        {"id": "M3", "foundational": False},
        {"id": "M4", "foundational": False},
    ]

    # 人工设定的模拟答题前信心和答题结果。
    # 这些是模拟器内部设定，不直接传给 policy。
    simulated_answers = {
        "M1": (0.8, 1),
        "M2": (0.6, 0),
        "M3": (0.7, 0),
        "M4": (0.9, 1),
    }

    # 没有实际观察依据的状态先保持 unknown。
    state = {
        "mastery": "unknown",
        "uncertainty": "unknown",
        "selection_quality": "unknown",
    }

    confidence_records: list[tuple[float, int]] = []
    history = []

    print("\n--- 开始多步模拟测试 ---")

    for step in range(1, 5):
        # 当前题开始前，只使用之前已经完成的信心记录。
        decision = allocate_control(
            state=state,
            eligible_tasks=remaining_tasks,
            confidence_records=confidence_records,
            step=step,
        )

        available_ids = decision["task_ids"]

        # 测试中的简化学生行为：选择提供列表里的第一道题。
        selected_id = available_ids[0]

        # 模拟答题前报告信心，以及之后产生的答题结果。
        simulated_confidence, outcome = simulated_answers[selected_id]
        reported_confidence = None

        if decision["confidence_support"]["ask_before_answer"]:
            reported_confidence = simulated_confidence

        # 答题完成后，才把报告的信心和结果配对保存。
        if reported_confidence is not None:
            confidence_records.append((reported_confidence, outcome))

        history.append({
            "step": step,
            "control": decision["control"],
            "candidate_ids": list(available_ids),
            "selected_id": selected_id,
            "prior_record_count": decision["confidence_signal"]["count"],
            "reported_confidence": reported_confidence,
            "outcome": outcome,
        })

        print(
            f"第 {step} 步："
            f"控制={decision['control']}，"
            f"选择={selected_id}，"
            f"此前信心记录={decision['confidence_signal']['count']} 条，"
            f"报告信心={reported_confidence}，"
            f"答题结果={outcome}"
        )

        # 已做题目不再作为后续候选题。
        remaining_tasks = [
            task for task in remaining_tasks
            if task["id"] != selected_id
        ]

    # 验证决策确实只看到了之前完成的记录。
    assert [item["prior_record_count"] for item in history] == [0, 1, 1, 2]

    # 验证暂定的第 1、3 题收集计划。
    assert [
        item["reported_confidence"] is not None
        for item in history
    ] == [True, False, True, False]

    # 前三步多于一道题，状态未知时使用共享控制；
    # 最后只剩一道题，使用 AI 控制。
    assert [item["control"] for item in history] == [
        "shared_control",
        "shared_control",
        "shared_control",
        "ai_control",
    ]

    assert len(confidence_records) == 2
    assert not remaining_tasks

    print("多步模拟测试通过。")
    print("最终信心记录：", confidence_records)


if __name__ == "__main__":
    run_tests()
    run_mock_simulation()