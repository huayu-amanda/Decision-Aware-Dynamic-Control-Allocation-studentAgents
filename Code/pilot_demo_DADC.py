"""DADC-specific pilot demo entry.

This file is intentionally independent from pilot_demo.py.

The demo:
- uses ActionDADC for proficiency-enhanced prompting;
- uses the DADC control-allocation policy;
- supports multiple primary KCs in selection and mastery updates;
- stores KC mastery and evidence in the current Memory instance.

This is an illustrative simulation, not a real student experiment.
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

from action_DADC import ActionDADC
from llm_client import LLMClient
from memory import Memory
from policy_prototype import allocate_control
from profile_extended import Profile as ExtendedProfile
from profile_extended import load_simulation_profile
from python_task_source import load_python_tasks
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
from task_selection import choose_task
from utils import save_json


LOW_BIN = 0.40
HIGH_BIN = 0.70
MIN_EVIDENCE_FOR_KNOWN = 2


def _task_from_question(question: dict) -> dict:
    """Convert one source question into the task structure consumed by the pilot."""

    # Preserve the original field for selection diagnostics. In
    # particular, duplicate KCs should remain visible to reason_codes.
    primary_kcs = question.get("primary_kcs", [])
    normalized_kcs, _ = _normalize_primary_kcs(primary_kcs)

    # The legacy Action interface still expects one know_name.
    # This is a compatibility field, not a claim that the first KC is
    # the only KC tested by the question.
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

        # The simulated outcome is filled in before ActionDADC is called.
        "score": 0,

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

    # Preserve an explicitly supplied runtime rank, if present.
    if question.get("difficulty_rank_runtime") is not None:
        task["difficulty_rank_runtime"] = question[
            "difficulty_rank_runtime"
        ]

    return task


def _task_primary_kcs(question: dict) -> list[str]:
    primary_kcs, _ = _normalize_primary_kcs(
        question.get("primary_kcs", [])
    )
    return primary_kcs


def _ordered_target_kcs(
    practices: list[dict],
    kc_mastery: dict,
    simulation,
) -> list[str]:
    """
    Build an ordered target-KC list from all remaining questions.

    Rule:
    1) enumerate all KCs still present in remaining questions;
    2) rank by task-selection preference:
       - practice_weak_topics: lower score first;
       - prefer_challenge: higher score first;
       - default: first-seen order.
    3) unknown score stays after known scores in ranked modes.
    """
    seen: set[str] = set()
    available_kcs: list[str] = []

    for question in practices:
        for concept in _task_primary_kcs(question):
            if concept not in seen:
                seen.add(concept)
                available_kcs.append(concept)

    if not available_kcs:
        return []

    preference = str(
        getattr(getattr(simulation, "task_selection", None), "preference", "")
    ).strip()

    scored: list[tuple[str, float | None]] = []

    for concept in available_kcs:
        snapshot = get_mastery_for_policy(kc_mastery, concept)
        score = snapshot.get("score")
        scored.append((concept, float(score) if score is not None else None))

    if preference == "practice_weak_topics":
        known = sorted(
            [item for item in scored if item[1] is not None],
            key=lambda item: item[1],
        )
        unknown = [item for item in scored if item[1] is None]
        return [concept for concept, _ in known + unknown]

    if preference == "prefer_challenge":
        known = sorted(
            [item for item in scored if item[1] is not None],
            key=lambda item: item[1],
            reverse=True,
        )
        unknown = [item for item in scored if item[1] is None]
        return [concept for concept, _ in known + unknown]

    return available_kcs


def _target_batches(target_kcs: list[str]) -> list[list[str]]:
    """
    Build explicit target-switch batches.

    Attempt order:
    1) primary batch: up to first 3 target KCs (coverage-oriented).
    2) fallback batches: each remaining target KC alone.
    """
    if not target_kcs:
        return []

    primary = target_kcs[:3]
    batches: list[list[str]] = [primary]

    for concept in target_kcs[3:]:
        batches.append([concept])

    return batches


def candidate_tasks(
    practices: list[dict],
    target_kcs: list[str],
    *,
    max_candidates: int = 12,
) -> list[dict]:
    """
    Build candidates from all remaining questions by target KCs.

    The pool is assembled in two phases:
    1) round-robin across target-KC buckets to maximize KC coverage;
    2) fill from the rest of remaining questions to keep enough options.
    """

    buckets: dict[str, list[dict]] = defaultdict(list)
    for question in practices:
        question_kcs = _task_primary_kcs(question)
        matched = False

        for concept in target_kcs:
            if concept in question_kcs:
                buckets[concept].append(question)
                matched = True

        if not matched:
            continue

    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    # Round-robin to avoid one KC dominating the candidate pool.
    if target_kcs:
        pending = True
        while pending and len(chosen) < max_candidates:
            pending = False

            for concept in target_kcs:
                queue = buckets.get(concept, [])

                while queue:
                    question = queue.pop(0)
                    qid = str(question.get("id", ""))

                    if qid in chosen_ids:
                        continue

                    chosen.append(question)
                    chosen_ids.add(qid)
                    pending = True
                    break

                if len(chosen) >= max_candidates:
                    break

    # Fill remaining slots from all remaining questions.
    if len(chosen) < max_candidates:
        for question in practices:
            qid = str(question.get("id", ""))

            if qid in chosen_ids:
                continue

            chosen.append(question)
            chosen_ids.add(qid)

            if len(chosen) >= max_candidates:
                break

    return [_task_from_question(question) for question in chosen]


def _clamp(value: float, low: float = 0.05, high: float = 0.95) -> float:
    return max(low, min(high, value))


def estimate_outcome_by_proficiency(
    simulation_id: str,
    simulation,
    memory: Memory,
    student_id: int,
    task: dict,
    step: int,
) -> tuple[int, float]:
    """Estimate a demo outcome from proficiency and difficulty.

    For compatibility, this retains the previous DADC behavior: the
    proficiency used for the simulated outcome is the first/legacy concept's
    DNeuralCDM value.

    It does not use the newly updated KC mastery state and is not a real
    assessment of the student's submitted answer.
    """

    concept = task.get("concept", "")

    prof = memory.knowledge_proficiency.value(
        student_id,
        concept,
        max(0, step - 2),
    )

    # Default prior when no proficiency exists for the concept.
    p = float(prof) if prof is not None else 0.55

    rank = int(task.get("difficulty_rank", 2))
    p -= 0.10 * max(0, rank - 1)

    if bool(task.get("foundational", False)):
        p += 0.08

    preference = getattr(simulation.task_selection, "preference", "")
    difficulty = str(task.get("difficulty", ""))

    if (
        preference == "prefer_challenge"
        and difficulty in {"challenge", "medium_hard"}
    ):
        p -= 0.05
    elif preference == "practice_weak_topics":
        p -= 0.03

    p = _clamp(p)

    rng = random.Random(f"{simulation_id}|{task.get('id')}|{step}")
    outcome = int(rng.random() < p)

    return outcome, p


def _initial_primary_kcs(practices: list[dict]) -> list[str]:
    """Collect all valid primary KCs in first-seen order."""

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


def _state_from_score(score: float) -> str:
    if score < LOW_BIN:
        return "low"
    if score < HIGH_BIN:
        return "medium"
    return "high"


def _filter_practices_by_kc_scope(
    practices: list[dict],
    kc_scope: list[str] | None,
    kc_match_mode: str,
) -> list[dict]:
    """
    Keep only questions within user-selected KC practice scope.

    any: at least one primary KC is in selected scope.
    all: every primary KC of the question is in selected scope.
    """
    if not kc_scope:
        return list(practices)

    normalized_scope, _ = _normalize_primary_kcs(kc_scope)
    allowed = set(normalized_scope)

    if not allowed:
        return []

    if kc_match_mode not in {"any", "all"}:
        raise ValueError("kc_match_mode must be 'any' or 'all'")

    filtered: list[dict] = []

    for question in practices:
        primary_kcs, _ = _normalize_primary_kcs(
            question.get("primary_kcs", [])
        )

        if not primary_kcs:
            continue

        if kc_match_mode == "any":
            if any(concept in allowed for concept in primary_kcs):
                filtered.append(question)
            continue

        if all(concept in allowed for concept in primary_kcs):
            filtered.append(question)

    return filtered


def _apply_initial_mastery_overrides(
    kc_mastery: dict,
    overrides: Mapping[str, float] | None,
) -> None:
    """
    Apply user-configured initial KC proficiency overrides once at startup.

    Overrides affect only the initial memory snapshot and are not re-applied
    during the simulation loop.
    """
    if not overrides:
        return

    for raw_kc, raw_score in overrides.items():
        if not isinstance(raw_kc, str):
            continue

        kc_list, _ = _normalize_primary_kcs([raw_kc])
        if not kc_list:
            continue

        concept = kc_list[0]

        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            continue

        score = max(0.0, min(1.0, score))

        kc_mastery[concept] = {
            "score": score,
            "state": _state_from_score(score),
            "evidence": MIN_EVIDENCE_FOR_KNOWN,
            "source": "user_config",
        }


def _attach_mastery_to_tasks(
    tasks: list[dict],
    kc_mastery: dict,
) -> None:
    """Attach one mastery snapshot per primary KC to each candidate."""

    for task in tasks:
        primary_kcs, _ = _normalize_primary_kcs(
            task.get("primary_kcs", [])
        )

        mastery_by_kc = {
            concept: get_mastery_for_policy(kc_mastery, concept)
            for concept in primary_kcs
        }

        task["mastery_by_kc"] = mastery_by_kc

        # Keep the legacy first-concept fields for compatibility with
        # existing logging and other consumers.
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
    """Preserve the existing policy's first-candidate focus behavior."""

    if eligible:
        primary_kcs, _ = _normalize_primary_kcs(
            eligible[0].get("primary_kcs", [])
        )

        if primary_kcs:
            return get_mastery_for_policy(kc_mastery, primary_kcs[0])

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
    """Build a termination record without inventing an answer outcome."""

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
    kc_scope: list[str] | None = None,
    kc_match_mode: str = "any",
    initial_mastery_overrides: Mapping[str, float] | None = None,
) -> dict:
    llm = LLMClient(provider=llm_provider)
    action = ActionDADC(llm)
    memory = Memory(base_student_id, data_dir)

    profile = ExtendedProfile(
        base_student_id,
        data_dir,
        simulation=simulation,
    )

    scoped_practices = _filter_practices_by_kc_scope(
        practices,
        kc_scope,
        kc_match_mode,
    )
    remaining = list(scoped_practices)
    confidence_records: list[tuple[float, int]] = []
    history: list[dict] = []
    no_allocation = None

    # Initialize every primary KC, not only the first KC of each question.
    initial_concepts = _initial_primary_kcs(scoped_practices)

    initial_mastery = initialize_kc_mastery(
        memory=memory,
        student_id=base_student_id,
        concepts=initial_concepts,
        time_step=1,
    )

    # The current demo starts from proficiency priors on every run.
    # It does not load a previous run's KC state automatically.
    _apply_initial_mastery_overrides(
        initial_mastery,
        initial_mastery_overrides,
    )
    memory.set_kc_mastery(initial_mastery)

    for step in range(1, len(scoped_practices) + 1):
        if not remaining:
            break

        # Read the latest committed KC state from Memory for this step.
        kc_mastery = memory.get_kc_mastery()

        target_kcs = _ordered_target_kcs(
            remaining,
            kc_mastery,
            simulation,
        )
        target_batches = _target_batches(target_kcs)

        if not target_batches:
            target_batches = [[]]

        selected = None
        selection_reason = ""
        selection_score_details = None
        selected_policy_task_ids: list[str] = []
        selected_policy_state = None
        selected_decision = None
        selected_target_batch: list[str] = []
        last_policy_task_ids: list[str] = []
        last_policy_state = None
        selection_attempts: list[dict] = []
        terminal_reason_code = "NO_TASK_SELECTED"
        terminal_reason = "没有选出可用题目。"
        terminal_score_details = None

        # Use the previous completed question's primary KCs as graph
        # reference KCs. At the first step there is no reference question.
        graph_anchor_kcs = (
            history[-1].get("selected_primary_kcs", [])
            if history
            else []
        )

        for attempt_index, target_batch in enumerate(target_batches, start=1):
            eligible = candidate_tasks(
                remaining,
                target_batch,
                max_candidates=12,
            )

            if not eligible:
                selection_attempts.append({
                    "attempt": attempt_index,
                    "target_kcs": list(target_batch),
                    "reason_code": "NO_ELIGIBLE_FOR_TARGET_KCS",
                    "candidate_ids": [],
                })
                continue

            _attach_mastery_to_tasks(eligible, kc_mastery)

            policy_tasks = [
                {
                    "id": task["id"],
                    "foundational": task["foundational"],
                }
                for task in eligible
            ]

            if target_batch:
                mastery_snapshot = get_mastery_for_policy(
                    kc_mastery,
                    target_batch[0],
                )
            else:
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

            policy_task_ids = [
                str(task_id)
                for task_id in (decision.get("task_ids") or [])
            ]
            last_policy_task_ids = list(policy_task_ids)
            last_policy_state = dict(policy_state)

            if not policy_task_ids:
                selection_attempts.append({
                    "attempt": attempt_index,
                    "target_kcs": list(target_batch),
                    "reason_code": "POLICY_RETURNED_NO_TASK_IDS",
                    "candidate_ids": [],
                    "policy_state": dict(policy_state),
                })

                terminal_reason_code = "POLICY_RETURNED_NO_TASK_IDS"
                terminal_reason = "控制分配策略没有返回候选题。"
                terminal_score_details = None
                continue

            # Continue using the same mastery boundary and scoring logic.
            selection = choose_task(
                simulation,
                eligible,
                constrained_ids=policy_task_ids,
                relation_graph=memory.relation_graph,
                graph_anchor_kcs=graph_anchor_kcs,
            )

            score_details = selection.get("score_details") or {}
            reason_code = score_details.get(
                "reason_code",
                "NO_TASK_SELECTED",
            )

            selection_attempts.append({
                "attempt": attempt_index,
                "target_kcs": list(target_batch),
                "reason_code": reason_code,
                "candidate_ids": policy_task_ids,
                "policy_state": dict(policy_state),
            })

            if selection["task"] is not None:
                selected = selection["task"]
                selection_reason = selection["reason"]
                selection_score_details = selection.get("score_details")
                selected_policy_task_ids = policy_task_ids
                selected_policy_state = policy_state
                selected_decision = decision
                selected_target_batch = list(target_batch)
                break

            terminal_reason_code = reason_code
            terminal_reason = selection.get("reason", "没有选出可用题目。")
            terminal_score_details = score_details

            # Explicit target-switch rule:
            # only boundary failures trigger reallocation to next KC targets.
            if reason_code != "NO_ITEM_WITHIN_MASTERY_BOUNDARY":
                break

        if selected is None:
            # All target-KC batches failed after explicit reallocation attempts.
            if (
                selection_attempts
                and all(
                    item.get("reason_code")
                    == "NO_ITEM_WITHIN_MASTERY_BOUNDARY"
                    for item in selection_attempts
                )
            ):
                terminal_reason_code = "NO_ITEM_WITHIN_MASTERY_BOUNDARY_ALL_TARGET_KCS"
                terminal_reason = "所有目标 KC 经过重新分配后，仍无符合 mastery 边界的题目。"

            score_details = dict(terminal_score_details or {})
            score_details["target_reallocation_attempts"] = selection_attempts
            score_details["target_kc_order"] = target_kcs

            if last_policy_state is None:
                last_policy_state = {
                    "mastery": "unknown",
                    "mastery_concept": "unknown",
                    "mastery_score": None,
                    "mastery_evidence": 0,
                    "uncertainty": derive_uncertainty_from_agent_output(history),
                    "alignment": derive_alignment_placeholder(),
                    "selection_quality": (
                        derive_selection_quality_from_agent_output(history, profile)
                        if history
                        else "unknown"
                    ),
                }

            no_allocation = _no_allocation(
                step=step,
                reason_code=terminal_reason_code,
                reason=terminal_reason,
                policy_state=last_policy_state,
                candidate_ids=last_policy_task_ids,
                score_details=score_details,
            )

            print(
                "No task selected "
                f"for student={base_student_id}, "
                f"step={step}, reason_code={terminal_reason_code}."
            )
            break

        selected_primary_kcs, kc_reason_codes = _normalize_primary_kcs(
            selected.get("primary_kcs", [])
        )

        selected_practice = selected["practice"]

        outcome, outcome_prob = estimate_outcome_by_proficiency(
            simulation_id=simulation_id,
            simulation=simulation,
            memory=memory,
            student_id=base_student_id,
            task=selected,
            step=step,
        )

        selected_practice["score"] = outcome

        # ActionDADC writes the existing single factual record. The new
        # question-level evidence record below is separate metadata and does
        # not write another factual record.
        agent_output = action.simulate_practice(
            profile,
            memory,
            selected_practice,
            step,
        )

        parsed = agent_output["parsed_response"]
        outcome = int(selected_practice.get("score", 0))

        reported_confidence = None

        if selected_decision["confidence_support"]["ask_before_answer"]:
            reported_confidence = derive_reported_confidence(
                parsed.get("task4", ""),
                simulation,
            )
            confidence_records.append((reported_confidence, outcome))

        history.append({
            "step": step,
            "exercise_id": selected_practice.get("exer_id"),
            "true_concept": agent_output["true_concept"],
            "control": selected_decision["control"],
            "support": selected_decision["support"],
            "candidate_ids": selected_policy_task_ids,
            "target_kcs": selected_target_batch,
            "target_reallocation_attempts": selection_attempts,
            "selected_id": selected["id"],
            "selection_reason": selection_reason,
            "selection_score_details": selection_score_details,

            # Legacy field retained.
            "selected_concept": selected["concept"],

            # New multi-KC replay fields.
            "selected_primary_kcs": selected_primary_kcs,
            "selected_related_kcs": selected.get("related_kcs", []),
            "selected_kc_reason_codes": kc_reason_codes,
            "mastery_by_kc_before_answer": selected.get(
                "mastery_by_kc",
                {},
            ),

            "selected_difficulty": selected["difficulty"],
            "estimated_success_prob": round(outcome_prob, 3),
            "selected_foundational": selected["foundational"],
            "selected_prerequisites": selected["prerequisites"],
            "policy_state": dict(selected_policy_state),
            "reported_confidence": reported_confidence,
            "outcome": outcome,
            "agent_task1": parsed.get("task1"),
            "agent_task2": parsed.get("task2"),
            "agent_task4": parsed.get("task4"),
            "confidence_signal": selected_decision["confidence_signal"],
            "proficiency_snapshot": agent_output.get(
                "proficiency_snapshot"
            ),
        })

        # Use the original primary_kcs field so duplicates and invalid entries
        # remain visible in the update result's reason codes.
        update_result = update_multi_kc_mastery(
            kc_mastery=kc_mastery,
            concepts=selected.get("primary_kcs", []),
            outcome=outcome,
            agent_task1=parsed.get("task1", ""),
            agent_task4=parsed.get("task4", ""),
        )

        # Commit the updated mastery snapshots to Memory.
        memory.set_kc_mastery(kc_mastery)

        # Record one question-level event. This does not append another
        # factual memory record.
        memory.record_kc_evidence(
            exercise_id=selected["id"],
            step=step,
            outcome=outcome,
            update_result=update_result,
        )

        # Keep the legacy updated_state fields focused on the first KC.
        # The complete update is available in kc_update_details.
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

        # A stopped allocation is separate from answered-question history:
        # it has no outcome and should not count as an answered step.
        "no_allocation": no_allocation,

        # Final in-memory snapshot and evidence events are included in the
        # replay result. They are not automatically loaded by a future run.
        "final_kc_mastery": memory.get_kc_mastery(),
        "kc_evidence_events": memory.get_kc_evidence_events(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DADC pilot with proficiency-enhanced prompting.",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/demo_DADC"),
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path("Code/pilot_demo_DADC"),
    )
    parser.add_argument(
        "--extended-profiles",
        type=Path,
        default=Path("Code/generated_profiles/extended_profiles_DADC.json"),
    )
    parser.add_argument("--student-id", type=int, default=None)
    parser.add_argument(
        "--simulation-ids",
        default="student_A_DADC,student_B_DADC",
    )
    parser.add_argument("--max-steps", type=int, default=21)
    parser.add_argument(
        "--llm-provider",
        choices=["mock", "openai"],
        default="openai",
    )
    parser.add_argument(
        "--kc-scope",
        default="",
        help="Comma-separated KC names to constrain practice scope.",
    )
    parser.add_argument(
        "--kc-match-mode",
        choices=["any", "all"],
        default="any",
        help="KC scope rule: any=intersect, all=subset.",
    )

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
                f"primary_kcs={item['selected_primary_kcs']} | "
                f"outcome={item['outcome']} | "
                f"confidence={item['reported_confidence']} | "
                f"proficiency={item.get('proficiency_snapshot')}"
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

    kc_scope, _ = _normalize_primary_kcs(
        [item.strip() for item in args.kc_scope.split(",") if item.strip()]
    )

    results = []

    for simulation_id in simulation_ids:
        base_student_id, simulation = load_simulation_profile(
            args.extended_profiles,
            simulation_id,
        )

        if (
            args.student_id is not None
            and base_student_id != args.student_id
        ):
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
            kc_scope=kc_scope,
            kc_match_mode=args.kc_match_mode,
        ))

    args.result_dir.mkdir(parents=True, exist_ok=True)

    save_json(
        args.result_dir / "two_agent_timeline.json",
        results,
    )

    save_json(
        args.result_dir / "summary.json",
        {
            "illustrative_only": True,
            "num_agents": len(results),
            "student_id": args.student_id,
            "llm_provider": args.llm_provider,
            "dadc_proficiency_prompting": True,
            "kc_scope": kc_scope,
            "kc_match_mode": args.kc_match_mode,
            "results": results,
        },
    )

    print_demo(results)
    print(f"\nResults saved to: {args.result_dir}")


if __name__ == "__main__":
    main()