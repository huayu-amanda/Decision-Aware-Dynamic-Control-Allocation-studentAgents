"""DADC-specific pilot demo entry.

This file is intentionally independent from pilot_demo.py to avoid modifying
original behavior. It keeps score=1 behavior unchanged, but strengthens
DNeuralCDM participation in LLM prompting through ActionDADC.
"""

import argparse
from pathlib import Path
from typing import Iterable

from action_DADC import ActionDADC
from llm_client import LLMClient
from memory import Memory
from policy_prototype import allocate_control
from profile_extended import Profile as ExtendedProfile
from profile_extended import load_simulation_profile
from student_state_adapter import (
    derive_alignment_placeholder,
    derive_mastery_from_agent_output,
    derive_reported_confidence,
    derive_selection_quality_from_agent_output,
    derive_uncertainty_from_agent_output,
)
from python_task_source import load_python_tasks
from task_selection import choose_task
from utils import save_json


def candidate_tasks(practices: list[dict], limit: int = 4) -> list[dict]:
    tasks = []

    for question in practices[:limit]:
        primary_kcs = question.get("primary_kcs", [])
        concept = primary_kcs[0] if primary_kcs else "unknown"
        difficulty = question.get("difficulty", "medium")
        difficulty_rank = int(question.get("difficulty_rank", 2))

        # Keep original score=1 behavior untouched.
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
            "score": 1,
            "primary_kcs": primary_kcs,
            "related_kcs": question.get("related_kcs", []),
        }

        tasks.append({
            "id": str(question["id"]),
            "foundational": bool(question.get("foundational", False)),
            "concept": concept,
            "difficulty": difficulty,
            "difficulty_rank": difficulty_rank,
            "prerequisites": question.get("prerequisites", []),
            "practice": practice,
            "python_question": question,
        })

    return tasks


def run_agent(
    simulation_id: str,
    base_student_id: int,
    simulation,
    practices: list[dict],
    data_dir: Path,
    llm_provider: str,
) -> dict:
    llm = LLMClient(provider=llm_provider)
    action = ActionDADC(llm)
    memory = Memory(base_student_id, data_dir)

    profile = ExtendedProfile(
        base_student_id,
        data_dir,
        simulation=simulation,
    )

    remaining = list(practices)
    confidence_records: list[tuple[float, int]] = []
    history = []

    for step in range(1, len(practices) + 1):
        if not remaining:
            break

        eligible = candidate_tasks(remaining)
        policy_tasks = [
            {"id": task["id"], "foundational": task["foundational"]}
            for task in eligible
        ]

        policy_state = {
            "mastery": derive_mastery_from_agent_output(history),
            "uncertainty": derive_uncertainty_from_agent_output(history),
            "alignment": derive_alignment_placeholder(),
            "selection_quality": (
                derive_selection_quality_from_agent_output(history, profile)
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

        if not decision["task_ids"]:
            break

        selected = next(
            task for task in eligible
            if task["id"] in decision["task_ids"]
        )

        if len(eligible) > 1:
            selection = choose_task(
                simulation,
                eligible,
                constrained_ids=decision["task_ids"],
            )
            selected = selection["task"] or eligible[0]
            selection_reason = selection["reason"]
        else:
            selection_reason = "目前只有一道可用题目。"

        selected_practice = selected["practice"]
        agent_output = action.simulate_practice(
            profile,
            memory,
            selected_practice,
            step,
        )

        parsed = agent_output["parsed_response"]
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
            "candidate_ids": decision["task_ids"],
            "selected_id": selected["id"],
            "selection_reason": selection_reason,
            "selected_concept": selected["concept"],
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
            "proficiency_snapshot": agent_output.get("proficiency_snapshot"),
        })

        history[-1]["updated_state"] = {
            "mastery": derive_mastery_from_agent_output(history),
            "uncertainty": derive_uncertainty_from_agent_output(history),
            "alignment": derive_alignment_placeholder(),
            "selection_quality": derive_selection_quality_from_agent_output(
                history,
                profile,
            ),
        }

        remaining = [
            task for task in remaining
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
        "success_rate": sum(outcomes) / len(outcomes) if outcomes else 0.0,
        "confidence_records": [
            {"confidence": confidence, "outcome": outcome}
            for confidence, outcome in confidence_records
        ],
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DADC pilot with proficiency-enhanced prompting.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/demo_DADC"))
    parser.add_argument("--result-dir", type=Path, default=Path("Code/pilot_demo_DADC"))
    parser.add_argument("--extended-profiles", type=Path, default=Path("Code/generated_profiles/extended_profiles.json"))
    parser.add_argument("--student-id", type=int, default=5)
    parser.add_argument("--simulation-ids", default="student_5_A,student_5_B")
    parser.add_argument("--max-steps", type=int, default=12)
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
                f"selected={item['selected_id']} | "
                f"outcome={item['outcome']} | "
                f"confidence={item['reported_confidence']} | "
                f"proficiency={item.get('proficiency_snapshot')}"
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
        "dadc_proficiency_prompting": True,
        "results": results,
    })

    print_demo(results)
    print(f"\nResults saved to: {args.result_dir}")


if __name__ == "__main__":
    main()
