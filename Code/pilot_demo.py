"""
统一演示入口：运行 student_5_A 和 student_5_B 的多步学生 Agent 演示。

本脚本只用于 method demonstration，不代表真实学生实验或学习效果结论。
"""

import argparse
from pathlib import Path
from typing import Iterable

from action import Action
from llm_client import LLMClient
from memory import Memory
from policy_prototype import allocate_control
from profile_extended import Profile as ExtendedProfile
from profile_extended import load_simulation_profile
from student_state_adapter import (
    _normalize_primary_kcs,
    derive_alignment_placeholder,
    derive_reported_confidence,
    derive_selection_quality_from_agent_output,
    derive_uncertainty_from_agent_output,
    get_mastery_for_policy,
    initialize_kc_mastery,
    update_multi_kc_mastery,
)
from python_task_source import load_python_tasks
from task_selection import choose_task
from utils import load_json, save_json





def candidate_tasks(practices: list[dict], limit: int = 4) -> list[dict]:
    """将题库题目转换为 pilot 使用的候选题结构。"""

    tasks = []

    for question in practices[:limit]:
        # 保留原始列表，便于选题和更新流程报告重复或无效 KC。
        primary_kcs = question.get("primary_kcs", [])
        normalized_kcs, _ = _normalize_primary_kcs(primary_kcs)

        # 旧 Action 接口仍使用一个 know_name。
        # 这只是兼容字段，不表示题目只考查第一个 KC。
        concept = normalized_kcs[0] if normalized_kcs else "unknown"

        difficulty = question.get("difficulty", "medium")
        difficulty_rank = int(question.get("difficulty_rank", 2))

        practice = {
            "exer_id": question["id"],
            "exer_content": question["description"],
            "exer_option": "",
            "exer_answer": str(
                question["test_cases"][0]["expected"]
                if question.get("test_cases")
                else ""
            ),
            "exer_analysis": "",
            "know_name": concept,

            # 保留普通版原有演示行为：score 固定为 1。
            # 这不是对学生实际提交代码的测评结果。
            "score": 1,

            "primary_kcs": primary_kcs,
            "related_kcs": question.get("related_kcs", []),
        }

        task = {
            "id": str(question["id"]),
            "foundational": bool(question.get("foundational", False)),
            "concept": concept,
            "primary_kcs": primary_kcs,
            "related_kcs": question.get("related_kcs", []),
            "difficulty": difficulty,
            "difficulty_rank": difficulty_rank,
            "prerequisites": question.get("prerequisites", []),
            "practice": practice,
            "python_question": question,
        }

        # 若题库显式提供运行时 rank，则保留。
        if question.get("difficulty_rank_runtime") is not None:
            task["difficulty_rank_runtime"] = question[
                "difficulty_rank_runtime"
            ]

        tasks.append(task)

    return tasks


def _initial_primary_kcs(practices: list[dict]) -> list[str]:
    """按首次出现顺序收集所有有效 primary KC。"""

    concepts: list[str] = []
    seen: set[str] = set()

    for question in practices:
        primary_kcs, _ = _normalize_primary_kcs(
            question.get("primary_kcs", [])
        )

        for concept in primary_kcs:
            if concept not in seen:
                seen.add(concept)
                concepts.append(concept)

    return concepts


def _attach_mastery_to_tasks(
    tasks: list[dict],
    kc_mastery: dict,
) -> None:
    """为每道题的每个 primary KC 附加掌握度快照。"""

    for task in tasks:
        primary_kcs, _ = _normalize_primary_kcs(
            task.get("primary_kcs", [])
        )

        mastery_by_kc = {
            concept: get_mastery_for_policy(kc_mastery, concept)
            for concept in primary_kcs
        }

        task["mastery_by_kc"] = mastery_by_kc

        # 保留原来的单 KC 字段，供旧代码和旧回放使用。
        if primary_kcs:
            legacy_snapshot = mastery_by_kc[primary_kcs[0]]
        else:
            legacy_snapshot = {
                "concept": "unknown",
                "score": None,
                "state": "unknown",
                "evidence": 0,
                "source": "missing_primary_kcs",
            }

        task["mastery_state"] = legacy_snapshot["state"]
        task["mastery_score"] = legacy_snapshot["score"]
        task["mastery_evidence"] = legacy_snapshot["evidence"]


def _policy_mastery_snapshot(
    kc_mastery: dict,
    eligible: list[dict],
) -> dict:
    """
    控制分配策略继续沿用原来的焦点选择方式：
    使用第一道候选题的第一个有效 primary KC。

    多 KC 聚合选题由 choose_task() 单独处理。
    """

    if eligible:
        primary_kcs, _ = _normalize_primary_kcs(
            eligible[0].get("primary_kcs", [])
        )

        if primary_kcs:
            return get_mastery_for_policy(
                kc_mastery,
                primary_kcs[0],
            )

    return {
        "concept": "unknown",
        "score": None,
        "state": "unknown",
        "evidence": 0,
        "source": "missing_primary_kcs",
    }


def _no_allocation(
    *,
    step: int,
    reason_code: str,
    reason: str,
    policy_state: dict,
    candidate_ids: list[str],
    score_details: dict | None = None,
) -> dict:
    """构造无分配终止记录；不为未作答题目虚构 outcome。"""

    return {
        "step": step,
        "control": "no_allocation",
        "reason_code": reason_code,
        "reason": reason,
        "candidate_ids": candidate_ids,
        "policy_state": dict(policy_state),
        "selection_score_details": score_details,
    }


def run_agent(
    simulation_id: str,
    base_student_id: int,
    simulation,
    practices: list[dict],
    data_dir: Path,
    llm_provider: str,
) -> dict:
    llm = LLMClient(provider=llm_provider)
    action = Action(llm)
    memory = Memory(base_student_id, data_dir)

    profile = ExtendedProfile(
        base_student_id,
        data_dir,
        simulation=simulation,
    )

    remaining = list(practices)
    confidence_records: list[tuple[float, int]] = []
    history: list[dict] = []
    no_allocation = None

    # 初始化所有有效 primary KC，而不是每题只取第一个。
    initial_concepts = _initial_primary_kcs(practices)

    initial_mastery = initialize_kc_mastery(
        memory=memory,
        student_id=base_student_id,
        concepts=initial_concepts,
        time_step=1,
    )

    # 当前 demo 每次运行都从 proficiency 先验初始化。
    # 不自动加载上一次运行保存的 KC 状态。
    memory.set_kc_mastery(initial_mastery)

    for step in range(1, len(practices) + 1):
        if not remaining:
            break

        # 每一步从 Memory 读取上一步提交的最新 KC 状态。
        kc_mastery = memory.get_kc_mastery()

        eligible = candidate_tasks(remaining)
        _attach_mastery_to_tasks(eligible, kc_mastery)

        policy_tasks = [
            {
                "id": task["id"],
                "foundational": task["foundational"],
            }
            for task in eligible
        ]

        mastery_snapshot = _policy_mastery_snapshot(
            kc_mastery,
            eligible,
        )

        policy_state = {
            "mastery": mastery_snapshot["state"],
            "mastery_concept": mastery_snapshot["concept"],
            "mastery_score": mastery_snapshot["score"],
            "mastery_evidence": mastery_snapshot["evidence"],
            "uncertainty": derive_uncertainty_from_agent_output(history),
            "alignment": derive_alignment_placeholder(),
            "selection_quality": (
                derive_selection_quality_from_agent_output(
                    history,
                    profile,
                )
                if history
                else "unknown"
            ),
        }

        decision = allocate_control(
            state=policy_state,
            eligible_tasks=policy_tasks,
            confidence_records=confidence_records,
            step=step,
        )

        policy_task_ids = [
            str(task_id)
            for task_id in (decision.get("task_ids") or [])
        ]

        if not policy_task_ids:
            no_allocation = _no_allocation(
                step=step,
                reason_code="POLICY_RETURNED_NO_TASK_IDS",
                reason="控制分配策略没有返回候选题，停止本步选题。",
                policy_state=policy_state,
                candidate_ids=[],
            )

            print(
                "No task IDs returned by policy "
                f"for student={base_student_id}, step={step}."
            )
            break

        # 无论候选题数量是多少，都执行 choose_task。
        # 只有一道候选题时，也不能绕过 mastery 难度边界。
        #
        # 使用上一道已完成题目的 primary KCs 作为图查询参考。
        # 第一步没有参考题目，因此图加分为 0。
        graph_anchor_kcs = (
            history[-1].get("selected_primary_kcs", [])
            if history
            else []
        )

        selection = choose_task(
            simulation,
            eligible,
            constrained_ids=policy_task_ids,
            relation_graph=memory.relation_graph,
            graph_anchor_kcs=graph_anchor_kcs,
        )

        if selection["task"] is None:
            score_details = selection.get("score_details") or {}
            reason_code = score_details.get(
                "reason_code",
                "NO_TASK_SELECTED",
            )

            no_allocation = _no_allocation(
                step=step,
                reason_code=reason_code,
                reason=selection.get("reason", "没有选出可用题目。"),
                policy_state=policy_state,
                candidate_ids=policy_task_ids,
                score_details=score_details,
            )

            print(
                "No task selected "
                f"for student={base_student_id}, "
                f"step={step}, reason_code={reason_code}."
            )
            break

        selected = selection["task"]
        selection_reason = selection["reason"]
        selection_score_details = selection.get("score_details")

        selected_primary_kcs, kc_reason_codes = _normalize_primary_kcs(
            selected.get("primary_kcs", [])
        )

        selected_practice = selected["practice"]

        # Action 会写入原有的一条 factual record。
        # 后面的 KC 证据记录只是额外元数据，不再写一条 factual record。
        agent_output = action.simulate_practice(
            profile,
            memory,
            selected_practice,
            step,
        )

        parsed = agent_output["parsed_response"]

        # 普通版保留原有行为：candidate_tasks() 中 score 固定为 1。
        outcome = int(selected_practice.get("score", 0))

        reported_confidence = None

        if decision["confidence_support"]["ask_before_answer"]:
            reported_confidence = derive_reported_confidence(
                parsed.get("task4", ""),
                simulation,
            )
            confidence_records.append((reported_confidence, outcome))

        history.append({
            "step": step,
            "exercise_id": selected_practice.get("exer_id"),
            "true_concept": agent_output["true_concept"],
            "control": decision["control"],
            "support": decision["support"],
            "candidate_ids": policy_task_ids,
            "selected_id": selected["id"],
            "selection_reason": selection_reason,
            "selection_score_details": selection_score_details,

            # 保留旧回放字段。
            "selected_concept": selected["concept"],

            # 与 DADC 版一致的多 KC 回放字段。
            "selected_primary_kcs": selected_primary_kcs,
            "selected_related_kcs": selected.get("related_kcs", []),
            "selected_kc_reason_codes": kc_reason_codes,
            "mastery_by_kc_before_answer": selected.get(
                "mastery_by_kc",
                {},
            ),

            "selected_difficulty": selected["difficulty"],
            "selected_foundational": selected["foundational"],
            "selected_prerequisites": selected["prerequisites"],
            "policy_state": dict(policy_state),
            "reported_confidence": reported_confidence,
            "outcome": outcome,
            "agent_task1": parsed.get("task1"),
            "agent_task2": parsed.get("task2"),
            "agent_task4": parsed.get("task4"),
            "confidence_signal": decision["confidence_signal"],
        })

        # 使用原始 primary_kcs，以保留重复、无效 KC 的诊断信息。
        update_result = update_multi_kc_mastery(
            kc_mastery=kc_mastery,
            concepts=selected.get("primary_kcs", []),
            outcome=outcome,
            agent_task1=parsed.get("task1", ""),
            agent_task4=parsed.get("task4", ""),
        )

        # 提交最新 KC 状态，供下一步选题读取。
        memory.set_kc_mastery(kc_mastery)

        # 每道题记录一次多 KC 证据事件。
        # 这里不会再次调用 reinforce()。
        memory.record_kc_evidence(
            exercise_id=selected["id"],
            step=step,
            outcome=outcome,
            update_result=update_result,
        )

        # 旧 updated_state 字段仍展示第一个 KC。
        # 完整的多 KC 更新明细保存在 kc_update_details。
        if selected_primary_kcs:
            first_updated_mastery = get_mastery_for_policy(
                kc_mastery,
                selected_primary_kcs[0],
            )
        else:
            first_updated_mastery = {
                "concept": "unknown",
                "score": None,
                "state": "unknown",
                "evidence": 0,
                "source": "missing_primary_kcs",
            }

        known_kc = [
            concept
            for concept, value in kc_mastery.items()
            if value.get("state") != "unknown"
        ]

        history[-1]["kc_update_details"] = update_result

        history[-1]["updated_state"] = {
            "mastery": first_updated_mastery["state"],
            "mastery_concept": first_updated_mastery["concept"],
            "mastery_score": first_updated_mastery["score"],
            "mastery_evidence": first_updated_mastery["evidence"],
            "known_kc_count": len(known_kc),
            "uncertainty": derive_uncertainty_from_agent_output(history),
            "alignment": derive_alignment_placeholder(),
            "selection_quality": derive_selection_quality_from_agent_output(
                history,
                profile,
            ),
        }

        remaining = [
            task
            for task in remaining
            if str(task.get("id", task.get("exer_id"))) != selected["id"]
        ]

    outcomes = [int(item["outcome"]) for item in history]

    return {
        "simulation_id": simulation_id,
        "base_student_id": base_student_id,
        "confidence_tendency": simulation.confidence.tendency,
        "task_selection_preference": simulation.task_selection.preference,
        "num_steps": len(history),
        "final_outcomes": outcomes,
        "success_rate": (
            sum(outcomes) / len(outcomes)
            if outcomes
            else 0.0
        ),
        "confidence_records": [
            {
                "confidence": confidence,
                "outcome": outcome,
            }
            for confidence, outcome in confidence_records
        ],
        "history": history,

        # 无分配记录不放入作答 history，因为它没有 outcome。
        "no_allocation": no_allocation,

        # 写入回放结果；重新运行时不会自动恢复。
        "final_kc_mastery": memory.get_kc_mastery(),
        "kc_evidence_events": memory.get_kc_evidence_events(),
    }



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a two-agent dynamic control allocation demonstration.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/demo"))
    parser.add_argument("--result-dir", type=Path, default=Path("Code/pilot_demo"))
    parser.add_argument("--extended-profiles", type=Path, default=Path("Code/generated_profiles/extended_profiles.json"))
    parser.add_argument("--student-id", type=int, default=5)
    parser.add_argument("--simulation-ids", default="student_5_A,student_5_B")
    parser.add_argument("--max-steps", type=int, default=21)
    parser.add_argument("--llm-provider", choices=["mock", "openai"], default="openai")
    return parser.parse_args()


def print_demo(results: Iterable[dict]) -> None:
    for result in results:
        print("\n" + "=" * 72)
        print(result["simulation_id"])

        print(
            f"Confidence: {result['confidence_tendency']} | "
            f"Selection: {result['task_selection_preference']}"
        )

        for item in result["history"]:
            print(
                f"Step {item['step']}: "
                f"exercise={item['exercise_id']} | "
                f"control={item['control']} | "
                f"support={item['support']} | "
                f"selected={item['selected_id']} | "
                f"primary_kcs={item['selected_primary_kcs']} | "
                f"outcome={item['outcome']} | "
                f"confidence={item['reported_confidence']}"
            )

        if result.get("no_allocation"):
            stopped = result["no_allocation"]
            print(
                f"Stopped at step {stopped['step']}: "
                f"control={stopped['control']} | "
                f"reason_code={stopped['reason_code']}"
            )

        print(f"Success rate: {result['success_rate']:.3f}")


def main() -> None:
    args = parse_args()

    python_source_dir = Path("datasource")
    practices = load_python_tasks(python_source_dir)
    practices = practices[:args.max_steps]

    if not practices:
        raise ValueError("No Python exercises found in datasource.")

    simulation_ids = [
        item.strip()
        for item in args.simulation_ids.split(",")
        if item.strip()
    ]

    results = []
    for simulation_id in simulation_ids:
        base_student_id, simulation = load_simulation_profile(
            args.extended_profiles,
            simulation_id,
        )
        if base_student_id != args.student_id:
            raise ValueError(
                f"{simulation_id} is based on student {base_student_id}, "
                f"not {args.student_id}."
            )

        results.append(run_agent(
            simulation_id=simulation_id,
            base_student_id=base_student_id,
            simulation=simulation,
            practices=practices,
            data_dir=args.data_dir,
            llm_provider=args.llm_provider,
        ))

    args.result_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.result_dir / "two_agent_timeline.json", results)
    save_json(args.result_dir / "summary.json", {
        "illustrative_only": True,
        "num_agents": len(results),
        "student_id": args.student_id,
        "llm_provider": args.llm_provider,
        "results": results,
    })

    print_demo(results)
    print(f"\nResults saved to: {args.result_dir}")


if __name__ == "__main__":
    main()
