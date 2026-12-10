"""
独立测试版：计算信心与实际结果的统计信息。

每条记录格式：
    (confidence, outcome)

confidence：答题前预测答对的概率，范围 0 到 1。
outcome：实际结果，答对为 1，答错为 0。

注意：
目前不根据统计值判断学生是否校准。
"""

from math import isfinite


# 论文中的初步设计
WINDOW_SIZE = 12
MIN_OBSERVATIONS = 8


def calculate_confidence_signal(
    records: list[tuple[float, int]],
) -> dict:
    """
    计算最近最多 12 条记录的信心统计。

    alignment 暂时始终为 unknown：
    后续确定分类规则并经过测试后再使用。
    """

    for confidence, outcome in records:
        if not isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(
                f"confidence 必须是 0 到 1 之间的有限数值：{confidence}"
            )

        if outcome not in (0, 1):
            raise ValueError(
                f"outcome 必须是 0 或 1：{outcome}"
            )

    recent = records[-WINDOW_SIZE:]
    count = len(recent)

    if count == 0:
        return {
            "count": 0,
            "prediction_error": None,
            "signed_bias": None,
            "alignment": "unknown",
            "reason": "没有信心与结果记录。",
        }

    # 平均平方预测误差
    prediction_error = sum(
        (confidence - outcome) ** 2
        for confidence, outcome in recent
    ) / count

    # 平均有符号偏差：
    # 正值表示信心平均高于结果，负值表示信心平均低于结果。
    signed_bias = sum(
        confidence - outcome
        for confidence, outcome in recent
    ) / count

    if count < MIN_OBSERVATIONS:
        reason = (
            f"只有 {count} 条记录，少于 {MIN_OBSERVATIONS} 条；"
            "统计值仅供查看，alignment 保持 unknown。"
        )
    else:
        reason = (
            f"已有 {count} 条记录，但校准分类规则尚未确定；"
            "统计值仅供查看，alignment 保持 unknown。"
        )

    return {
        "count": count,
        "prediction_error": prediction_error,
        "signed_bias": signed_bias,
        "alignment": "unknown",
        "reason": reason,
    }


def run_tests() -> None:
    cases = [
        {
            "name": "没有记录",
            "records": [],
            "expected_count": 0,
        },
        {
            "name": "只有 7 条记录",
            "records": [(0.8, 1)] * 7,
            "expected_count": 7,
        },
        {
            "name": "8 条信心高于结果的记录",
            "records": [(0.9, 0)] * 8,
            "expected_count": 8,
        },
        {
            "name": "8 条信心低于结果的记录",
            "records": [(0.8, 1)] * 8,
            "expected_count": 8,
        },
        {
            "name": "13 条记录，只使用最近 12 条",
            "records": [(0.9, 0)] + [(0.8, 1)] * 12,
            "expected_count": 12,
        },
    ]

    for case in cases:
        result = calculate_confidence_signal(case["records"])

        assert result["count"] == case["expected_count"], (
            f"{case['name']}：记录数量不符合预期"
        )
        assert result["alignment"] == "unknown", (
            f"{case['name']}：alignment 应暂时为 unknown"
        )

        print(f"\n测试：{case['name']}")
        print(f"  使用记录数：{result['count']}")
        print(f"  预测误差：{result['prediction_error']}")
        print(f"  有符号偏差：{result['signed_bias']}")
        print(f"  alignment：{result['alignment']}")
        print(f"  理由：{result['reason']}")

    # 检查正、负偏差是否计算正确。
    over = calculate_confidence_signal([(0.9, 0)] * 8)
    assert abs(over["prediction_error"] - 0.81) < 1e-9
    assert abs(over["signed_bias"] - 0.9) < 1e-9

    under = calculate_confidence_signal([(0.8, 1)] * 8)
    assert abs(under["prediction_error"] - 0.04) < 1e-9
    assert abs(under["signed_bias"] - (-0.2)) < 1e-9

    # 验证只使用最近 12 条。
    window = calculate_confidence_signal(
        [(0.9, 0)] + [(0.8, 1)] * 12
    )
    assert abs(window["prediction_error"] - 0.04) < 1e-9
    assert abs(window["signed_bias"] - (-0.2)) < 1e-9

    print("\n全部信心信号测试通过。")


if __name__ == "__main__":
    run_tests()