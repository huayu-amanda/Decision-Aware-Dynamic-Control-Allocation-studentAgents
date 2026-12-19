"""演示用题目选择模块。

兼容旧的单 KC 题目，同时支持多 primary KC 题目。

多 KC 规则：
- 题目边界取所有 primary KC 允许难度集合的交集。
- mastery 评分取各 KC 对当前难度的最低适配分。
- 弱项练习偏好使用各 KC 中最高的已知弱项分。
- KC 图只提供有限的可选辅助加分，不充当 mastery 或先修诊断。

以上聚合方式是保守、可解释的演示规则，不代表真实能力诊断。
"""

import math
from collections.abc import Mapping
from typing import Iterable

from utils import normalize_concept


RANK_SYSTEM_VERSION = "v2_6_sparse"

DIFFICULTY_FALLBACK_RANK = {
    "basic": 1,
    "medium": 2,
    "medium_hard": 3,
    "challenge": 4,
}

LEGACY_TO_RUNTIME_RANK = {
    1: 1,
    2: 3,
    3: 4,
    4: 6,
}

# Keep selection behavior configurable in one place.
MASTERY_ALLOWED_RUNTIME_RANKS = {
    "unknown": {1, 2, 3},
    "low": {1, 2, 3},
    "medium": {2, 3, 4},
    "high": {1, 2, 3, 4, 5, 6},
}

MASTERY_TARGET_RUNTIME_RANK = {
    "unknown": 2.0,
    "low": 2.0,
    "medium": 3.0,
    "high": 4.5,
}

SELECTION_WEIGHTS = {
    "mastery": 0.65,
    "preference": 0.35,
}

# Maximum additive graph bonus per candidate.
# Set to 0.0 to disable graph scoring without changing the caller.
GRAPH_MAX_BONUS = 0.03

LEGACY_PREFERENCE_COMPAT = {
    "prefer_challenge": {
        "difficulty_preference": "prefer_challenge",
        "kc_selection_preference": "default",
    },
    "practice_weak_topics": {
        "difficulty_preference": "default",
        "kc_selection_preference": "practice_weak_topics",
    },
}

VALID_MASTERY_STATES = {"unknown", "low", "medium", "high"}


def knowledge_profile_for_task(simulation, true_concept: str):
    target = normalize_concept(true_concept)

    for item in getattr(simulation, "knowledge", ()):
        if normalize_concept(item.concept_name) == target:
            return item

    return None


def _mastery_score_for_concept(task: dict, concept: str) -> float | None:
    """
    Read mastery score for a concept from task snapshots.

    Priority:
    1) task['mastery_by_kc'][concept]['score']
    2) legacy task-level mastery fields for single-KC tasks
    """
    norm = normalize_concept(concept)

    mapping = task.get("mastery_by_kc", {})
    if isinstance(mapping, Mapping):
        for key, snapshot in mapping.items():
            if normalize_concept(key) != norm:
                continue

            if not isinstance(snapshot, Mapping):
                continue

            score = snapshot.get("score")
            if score is None:
                return None

            value = _safe_float(score, float("nan"))
            if math.isfinite(value):
                return max(0.0, min(1.0, value))
            return None

    concepts, _ = _primary_kcs_for_task(task)
    if len(concepts) == 1 and concepts[0] == norm:
        score = task.get("mastery_score")
        if score is None:
            return None

        value = _safe_float(score, float("nan"))
        if math.isfinite(value):
            return max(0.0, min(1.0, value))

    return None


def _difficulty_rank(task: dict) -> int:
    if "difficulty_rank" in task and task["difficulty_rank"] is not None:
        return int(task["difficulty_rank"])

    label = str(task.get("difficulty", "medium")).strip().lower()
    return DIFFICULTY_FALLBACK_RANK.get(label, 2)


def _runtime_rank(task: dict) -> int:
    runtime = task.get("difficulty_rank_runtime")

    if runtime is not None:
        return int(runtime)

    legacy = _difficulty_rank(task)
    return LEGACY_TO_RUNTIME_RANK.get(legacy, 3)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default

    if not math.isfinite(result):
        return default

    return result


def _safe_evidence(value) -> int | float:
    """
    Preserve fractional effective evidence introduced by multi-KC updates.
    """
    evidence = max(0.0, _safe_float(value, 0.0))

    if evidence.is_integer():
        return int(evidence)

    return evidence


def _append_reason(reason_codes: list[str], code: str) -> None:
    if code not in reason_codes:
        reason_codes.append(code)


def _primary_kcs_for_task(task: dict) -> tuple[list[str], list[str]]:
    """
    Read and normalize the primary KCs of a task.

    Priority:
    1. task["primary_kcs"], when the key exists;
    2. task["practice"]["primary_kcs"], when the key exists;
    3. legacy task["concept"], only when no primary_kcs field exists.

    An explicitly empty primary_kcs list does not silently fall back to concept.
    """
    reason_codes: list[str] = []

    if "primary_kcs" in task:
        raw = task.get("primary_kcs")
        source = "task"
    else:
        practice = task.get("practice")
        if isinstance(practice, Mapping) and "primary_kcs" in practice:
            raw = practice.get("primary_kcs")
            source = "practice"
        else:
            raw = [task.get("concept", "")]
            source = "legacy_concept"

    if source == "legacy_concept":
        _append_reason(reason_codes, "LEGACY_CONCEPT_FALLBACK")

    if raw is None:
        raw = []
        _append_reason(reason_codes, "MISSING_PRIMARY_KCS")
    elif isinstance(raw, str):
        raw = [raw]
        _append_reason(reason_codes, "PRIMARY_KCS_STRING_COERCED")
    elif not isinstance(raw, (list, tuple)):
        raw = []
        _append_reason(reason_codes, "INVALID_PRIMARY_KCS")

    concepts: list[str] = []
    seen: set[str] = set()

    for value in raw:
        if not isinstance(value, str):
            _append_reason(reason_codes, "INVALID_PRIMARY_KC")
            continue

        concept = normalize_concept(value)

        if not concept or concept == "unknown":
            _append_reason(reason_codes, "INVALID_PRIMARY_KC")
            continue

        if concept in seen:
            _append_reason(reason_codes, "DUPLICATE_PRIMARY_KC")
            continue

        seen.add(concept)
        concepts.append(concept)

    if not concepts:
        _append_reason(reason_codes, "NO_VALID_PRIMARY_KCS")

    return concepts, reason_codes


def _mastery_snapshots_for_task(
    task: dict,
) -> tuple[list[dict], list[str]]:
    """
    Build one normalized mastery snapshot for each primary KC.

    Expected multi-KC input:

        task["mastery_by_kc"] = {
            "conditionals": {
                "state": "low",
                "score": 0.32,
                "evidence": 2,
            },
            "functions": {
                "state": "unknown",
                "score": None,
                "evidence": 0,
            },
        }

    For a single KC without a corresponding mastery_by_kc entry, the legacy
    task-level mastery fields remain supported.

    For a multi-KC task, missing per-KC mastery never falls back to the first
    KC's task-level fields; it is treated as unknown instead.
    """
    concepts, reason_codes = _primary_kcs_for_task(task)

    raw_mapping = task.get("mastery_by_kc", {})
    normalized_mapping: dict[str, dict] = {}

    if raw_mapping is None:
        raw_mapping = {}

    if not isinstance(raw_mapping, Mapping):
        _append_reason(reason_codes, "INVALID_MASTERY_BY_KC")
        raw_mapping = {}

    for key, value in raw_mapping.items():
        if not isinstance(key, str):
            _append_reason(reason_codes, "INVALID_MASTERY_KC_KEY")
            continue

        norm = normalize_concept(key)

        if not norm or norm == "unknown":
            _append_reason(reason_codes, "INVALID_MASTERY_KC_KEY")
            continue

        if norm in normalized_mapping:
            # Keep the first entry rather than silently overwriting it.
            _append_reason(reason_codes, "DUPLICATE_MASTERY_KC_KEY")
            continue

        if not isinstance(value, Mapping):
            _append_reason(reason_codes, "INVALID_KC_MASTERY_SNAPSHOT")
            continue

        normalized_mapping[norm] = dict(value)

    snapshots: list[dict] = []

    for concept in concepts:
        snapshot = normalized_mapping.get(concept)
        source = "mastery_by_kc"

        if snapshot is None:
            if len(concepts) == 1:
                snapshot = {
                    "state": task.get("mastery_state", "unknown"),
                    "score": task.get("mastery_score"),
                    "evidence": task.get("mastery_evidence", 0),
                }
                source = "legacy_task_fields"
                _append_reason(reason_codes, "LEGACY_MASTERY_FALLBACK")
            else:
                snapshot = {
                    "state": "unknown",
                    "score": None,
                    "evidence": 0,
                }
                source = "missing"
                _append_reason(reason_codes, "MISSING_KC_MASTERY")

        state = str(snapshot.get("state", "unknown")).strip().lower()

        if state not in VALID_MASTERY_STATES:
            state = "unknown"
            _append_reason(reason_codes, "INVALID_MASTERY_STATE")

        if state == "unknown":
            _append_reason(reason_codes, "UNKNOWN_KC_MASTERY")

        snapshots.append({
            "concept": concept,
            "state": state,
            "score": snapshot.get("score"),
            "evidence": _safe_evidence(snapshot.get("evidence", 0)),
            "source": source,
        })

    return snapshots, reason_codes


def _weakness_for_concept(
    simulation,
    concept: str,
    task: dict | None = None,
) -> tuple[float, str]:
    knowledge = knowledge_profile_for_task(simulation, concept)

    if knowledge is None and task is not None:
        # Fallback for demos whose simulation profile does not contain
        # aligned KC names (e.g., legacy/non-Python concept names).
        mastery_score = _mastery_score_for_concept(task, concept)

        if mastery_score is not None:
            return (1.0 - mastery_score), "mastery_score_fallback"

        # Unknown mastery keeps a neutral weakness so the preference axis
        # remains active without asserting a false profile signal.
        return 0.5, "mastery_unknown_fallback"

    if knowledge is None:
        return 0.0, "missing_profile"

    if getattr(knowledge, "attempts", 0) == 0:
        return 1.0, "no_attempts"

    correct_rate = _safe_float(
        getattr(knowledge, "correct_rate", 0.0),
        0.0,
    )

    weakness = max(0.0, min(1.0, 1.0 - correct_rate))
    return weakness, "profile_correct_rate"


def _weakness_score(simulation, task: dict) -> float:
    """
    Return weakness used by the legacy preference axis.

    Single KC: preserve the old lookup behavior.
    Multi KC: use the largest weakness among associated KCs.

    Note that this is based on simulation.knowledge, not kc_mastery.
    Missing profile entries retain the legacy value 0.0.
    """
    concepts, _ = _primary_kcs_for_task(task)

    if not concepts:
        # Preserve the legacy behavior for tasks without a usable KC.
        knowledge = knowledge_profile_for_task(
            simulation,
            task.get("concept", ""),
        )
        if knowledge is None:
            return 0.0

        if getattr(knowledge, "attempts", 0) == 0:
            return 1.0

        return max(
            0.0,
            min(
                1.0,
                1.0 - _safe_float(
                    getattr(knowledge, "correct_rate", 0.0),
                    0.0,
                ),
            ),
        )

    return max(
        _weakness_for_concept(simulation, concept, task)[0]
        for concept in concepts
    )


def _resolve_preference_axes(simulation) -> tuple[str, str, list[str]]:
    warnings = []
    selection = getattr(simulation, "task_selection", None)

    if selection is None:
        return "default", "default", warnings

    legacy = str(getattr(selection, "preference", "")).strip()
    new_diff = str(getattr(selection, "difficulty_preference", "")).strip()
    new_kc = str(getattr(selection, "kc_selection_preference", "")).strip()

    compat = LEGACY_PREFERENCE_COMPAT.get(
        legacy,
        {
            "difficulty_preference": "default",
            "kc_selection_preference": "default",
        },
    )

    resolved_diff = new_diff or compat["difficulty_preference"]
    resolved_kc = new_kc or compat["kc_selection_preference"]

    if new_diff and new_diff != compat["difficulty_preference"] and legacy:
        warnings.append(
            "preference_conflict:difficulty_preference overrides legacy preference"
        )

    if new_kc and new_kc != compat["kc_selection_preference"] and legacy:
        warnings.append(
            "preference_conflict:kc_selection_preference overrides legacy preference"
        )

    return resolved_diff or "default", resolved_kc or "default", warnings


def _mastery_alignment_score(task: dict) -> float:
    """
    Existing single-snapshot scoring rule.

    Evidence is kept as a float so fractional multi-KC evidence is not
    truncated. The existing reliability thresholds remain unchanged.
    """
    mastery_state = str(
        task.get("mastery_state", "unknown")
    ).strip().lower()

    evidence = _safe_evidence(task.get("mastery_evidence", 0))
    rank = _runtime_rank(task)
    target_rank = MASTERY_TARGET_RUNTIME_RANK.get(mastery_state, 2.0)

    # Unknown or low-evidence mastery should influence difficulty weakly.
    reliability = 1.0 if evidence >= 2 else 0.35

    if mastery_state == "unknown":
        reliability = 0.25

    distance_penalty = abs(rank - target_rank)
    score = 1.0 - (distance_penalty / 5.0)

    if mastery_state == "low" and bool(task.get("foundational", False)):
        score += 0.15

    if mastery_state == "high" and bool(task.get("foundational", False)):
        score -= 0.10

    return max(0.0, score) * reliability


def _single_snapshot_task(task: dict, snapshot: dict) -> dict:
    """
    Adapt one KC snapshot to the existing single-KC scoring function.
    """
    return {
        **task,
        "mastery_state": snapshot["state"],
        "mastery_score": snapshot["score"],
        "mastery_evidence": snapshot["evidence"],
    }


def _mastery_details_for_task(
    task: dict,
) -> tuple[float, list[dict], list[str]]:
    snapshots, reason_codes = _mastery_snapshots_for_task(task)

    if not snapshots:
        # Unknown fallback keeps untagged tasks usable, but does not claim
        # that they have a diagnosed KC.
        fallback_task = {
            **task,
            "mastery_state": "unknown",
            "mastery_score": None,
            "mastery_evidence": 0,
        }

        return _mastery_alignment_score(fallback_task), [], reason_codes

    details = []

    for snapshot in snapshots:
        snapshot_task = _single_snapshot_task(task, snapshot)
        alignment = _mastery_alignment_score(snapshot_task)

        allowed = MASTERY_ALLOWED_RUNTIME_RANKS.get(
            snapshot["state"],
            MASTERY_ALLOWED_RUNTIME_RANKS["unknown"],
        )

        details.append({
            "concept": snapshot["concept"],
            "mastery_state": snapshot["state"],
            "mastery_score": snapshot["score"],
            "mastery_evidence": snapshot["evidence"],
            "mastery_source": snapshot["source"],
            "alignment_score": round(alignment, 4),
            "allowed_runtime_ranks": sorted(allowed),
        })

    if len(details) == 1:
        aggregate = _mastery_alignment_score(
            _single_snapshot_task(task, snapshots[0])
        )
    else:
        # Conservative aggregation: a multi-KC question is limited by its
        # least-aligned KC. This is not a causal diagnosis.
        aggregate = min(
            _mastery_alignment_score(
                _single_snapshot_task(task, snapshot)
            )
            for snapshot in snapshots
        )
        _append_reason(reason_codes, "MULTI_KC_MIN_ALIGNMENT")

    return aggregate, details, reason_codes


def _preference_score(
    simulation,
    task: dict,
) -> tuple[float, str, str, list[str]]:
    difficulty_preference, kc_selection_preference, warnings = (
        _resolve_preference_axes(simulation)
    )
    rank = _runtime_rank(task)

    # Preserve existing axis precedence: challenge preference takes priority
    # when both preferences are set.
    if difficulty_preference == "prefer_challenge":
        challenge = ((rank - 1) / 5.0) - 0.5
        return (
            challenge,
            difficulty_preference,
            kc_selection_preference,
            warnings,
        )

    if kc_selection_preference == "practice_weak_topics":
        weakness = _weakness_score(simulation, task)
        return (
            weakness - 0.5,
            difficulty_preference,
            kc_selection_preference,
            warnings,
        )

    return 0.0, difficulty_preference, kc_selection_preference, warnings


def _final_task_score(simulation, task: dict) -> tuple[float, dict]:
    mastery_score, kc_details, reason_codes = _mastery_details_for_task(task)

    pref_score, diff_pref, kc_pref, warnings = _preference_score(
        simulation,
        task,
    )

    legacy_rank = _difficulty_rank(task)
    runtime_rank = _runtime_rank(task)

    total = (
        (SELECTION_WEIGHTS["mastery"] * mastery_score)
        + (SELECTION_WEIGHTS["preference"] * pref_score)
    )

    primary_kcs = [item["concept"] for item in kc_details]

    if len(kc_details) > 1:
        aggregation_method = "min_alignment"
        displayed_mastery_state = "multi_kc"
    elif len(kc_details) == 1:
        aggregation_method = "single_kc"
        displayed_mastery_state = kc_details[0]["mastery_state"]
    else:
        aggregation_method = "unknown_fallback"
        displayed_mastery_state = "unknown"

    weakness_details = []

    for concept in primary_kcs:
        weakness, source = _weakness_for_concept(
            simulation,
            concept,
            task,
        )
        weakness_details.append({
            "concept": concept,
            "weakness_score": round(weakness, 4),
            "source": source,
        })

    if (
        kc_pref == "practice_weak_topics"
        and any(
            item["source"] == "missing_profile"
            for item in weakness_details
        )
    ):
        _append_reason(reason_codes, "MISSING_KC_KNOWLEDGE_PROFILE")

    details = {
        "total": round(total, 4),
        "mastery_component": round(mastery_score, 4),
        "preference_component": round(pref_score, 4),
        "difficulty_preference": diff_pref,
        "kc_selection_preference": kc_pref,
        "rank_legacy": legacy_rank,
        "rank_runtime": runtime_rank,
        "rank_system_version": RANK_SYSTEM_VERSION,

        # Keep the original field for existing consumers.
        "mastery_state": displayed_mastery_state,

        # New multi-KC details.
        "primary_kcs": primary_kcs,
        "mastery_aggregation": aggregation_method,
        "kc_mastery_details": kc_details,
        "kc_weakness_details": weakness_details,
        "allowed_runtime_ranks": sorted(_allowed_runtime_ranks(task)),
        "reason_codes": reason_codes,
        "warnings": warnings,
    }

    return total, details


def _allowed_runtime_ranks(task: dict) -> set[int]:
    """
    For multi-KC questions, use the intersection of all KC boundaries.

    Missing KC mastery is unknown and therefore uses the unknown boundary.
    Untagged questions also use the unknown boundary.
    """
    snapshots, _ = _mastery_snapshots_for_task(task)

    if not snapshots:
        return set(MASTERY_ALLOWED_RUNTIME_RANKS["unknown"])

    allowed = None

    for snapshot in snapshots:
        kc_allowed = set(
            MASTERY_ALLOWED_RUNTIME_RANKS.get(
                snapshot["state"],
                MASTERY_ALLOWED_RUNTIME_RANKS["unknown"],
            )
        )

        if allowed is None:
            allowed = kc_allowed
        else:
            allowed &= kc_allowed

    return allowed if allowed is not None else set()


def _normalize_graph_anchor_kcs(
    anchor_kcs: Iterable[str] | None,
) -> list[str]:
    """
    Normalize the reference KCs used for graph queries.

    Empty or invalid entries are ignored. The placeholder "unknown" is not
    treated as a real KC.
    """
    if anchor_kcs is None:
        return []

    if isinstance(anchor_kcs, str):
        anchor_kcs = [anchor_kcs]

    anchors: list[str] = []
    seen: set[str] = set()

    for value in anchor_kcs:
        if not isinstance(value, str):
            continue

        concept = normalize_concept(value)

        if not concept or concept == "unknown" or concept in seen:
            continue

        seen.add(concept)
        anchors.append(concept)

    return anchors


def _graph_bonuses_for_candidates(
    candidates: list[dict],
    relation_graph,
    anchor_kcs: Iterable[str] | None,
) -> list[dict]:
    """
    Compute a bounded graph bonus for all eligible candidates.

    A candidate receives GRAPH_MAX_BONUS if at least one of its primary KCs
    has an edge to a different reference KC. Otherwise its bonus is zero.

    Graph queries are all-or-nothing for this selection round: if any query
    raises an exception, every candidate falls back to zero graph bonus.

    A graph edge is an association signal only, not a prerequisite or causal
    relation. The graph does not modify mastery or difficulty boundaries.
    """
    anchors = _normalize_graph_anchor_kcs(anchor_kcs)

    def fallback(
        reason_code: str,
        *,
        graph_status: dict | None = None,
        error_type: str | None = None,
    ) -> list[dict]:
        return [
            {
                "bonus": 0.0,
                "reason_code": reason_code,
                "anchor_kcs": list(anchors),
                "matched_pairs": [],
                "graph_status": graph_status,
                "error_type": error_type,
            }
            for _ in candidates
        ]

    if GRAPH_MAX_BONUS <= 0:
        return fallback("GRAPH_BONUS_DISABLED")

    if relation_graph is None:
        return fallback("GRAPH_NOT_PROVIDED")

    if not anchors:
        return fallback("GRAPH_NO_ANCHOR_KCS")

    try:
        status = relation_graph.status()

        if not isinstance(status, dict):
            return fallback("GRAPH_STATUS_INVALID")

        if not status.get("available", False):
            return fallback(
                status.get("reason_code", "GRAPH_UNAVAILABLE"),
                graph_status=status,
            )

        known_anchors = [
            concept
            for concept in anchors
            if relation_graph.concept_id(concept) is not None
        ]

        if not known_anchors:
            return fallback(
                "GRAPH_ANCHOR_KCS_NOT_FOUND",
                graph_status=status,
            )

        results: list[dict] = []

        for task in candidates:
            candidate_kcs, _ = _primary_kcs_for_task(task)

            known_candidate_kcs = [
                concept
                for concept in candidate_kcs
                if relation_graph.concept_id(concept) is not None
            ]

            if not candidate_kcs:
                results.append({
                    "bonus": 0.0,
                    "reason_code": "GRAPH_NO_CANDIDATE_KCS",
                    "anchor_kcs": list(anchors),
                    "matched_pairs": [],
                    "graph_status": status,
                    "error_type": None,
                })
                continue

            if not known_candidate_kcs:
                results.append({
                    "bonus": 0.0,
                    "reason_code": "GRAPH_CANDIDATE_KCS_NOT_FOUND",
                    "anchor_kcs": list(anchors),
                    "matched_pairs": [],
                    "graph_status": status,
                    "error_type": None,
                })
                continue

            matched_pairs = []

            for anchor in known_anchors:
                for candidate in known_candidate_kcs:
                    # The same KC is not treated as a graph-edge match.
                    if anchor == candidate:
                        continue

                    if relation_graph.is_related(anchor, candidate):
                        matched_pairs.append({
                            "anchor_kc": anchor,
                            "candidate_kc": candidate,
                        })

            results.append({
                "bonus": GRAPH_MAX_BONUS if matched_pairs else 0.0,
                "reason_code": (
                    "GRAPH_RELATED"
                    if matched_pairs
                    else "GRAPH_NO_MATCH"
                ),
                "anchor_kcs": list(anchors),
                "matched_pairs": matched_pairs,
                "graph_status": status,
                "error_type": None,
            })

        return results

    except Exception as exc:
        # Do not retain partial bonuses if a graph query fails.
        # The exception type is logged without interrupting recommendation.
        return fallback(
            "GRAPH_QUERY_FAILED",
            error_type=type(exc).__name__,
        )


def choose_task(
    simulation,
    eligible_tasks: list[dict],
    constrained_ids: Iterable[str] | None = None,
    *,
    relation_graph=None,
    graph_anchor_kcs: Iterable[str] | None = None,
) -> dict:
    """
    Select a task within both the policy candidate set and mastery boundary.

    The current legacy behavior for an empty constrained_ids iterable is
    preserved: it does not apply an ID filter. Callers should stop explicitly
    when the policy returns no task IDs.
    """
    constrained = set(str(item) for item in (constrained_ids or []))

    candidates = [
        task
        for task in eligible_tasks
        if not constrained or str(task["id"]) in constrained
    ]

    if not candidates:
        return {
            "task": None,
            "reason": "没有可供选择的候选题。",
            "score_details": {
                "rank_system_version": RANK_SYSTEM_VERSION,
                "reason_code": "NO_CANDIDATE_TASK",
                "candidates": [],
            },
        }

    bounded_candidates = [
        task
        for task in candidates
        if _runtime_rank(task) in _allowed_runtime_ranks(task)
    ]

    if not bounded_candidates:
        candidate_details = []

        for task in candidates:
            _, kc_details, reason_codes = _mastery_details_for_task(task)

            candidate_details.append({
                "id": str(task.get("id", "")),
                "rank_runtime": _runtime_rank(task),
                "mastery_state": (
                    kc_details[0]["mastery_state"]
                    if len(kc_details) == 1
                    else "multi_kc" if kc_details else "unknown"
                ),
                "primary_kcs": [
                    item["concept"]
                    for item in kc_details
                ],
                "kc_mastery_details": kc_details,
                "allowed_runtime_ranks": sorted(
                    _allowed_runtime_ranks(task)
                ),
                "reason_codes": reason_codes,
            })

        return {
            "task": None,
            "reason": "当前 mastery 难度边界内无可选题，停止本步选题。",
            "score_details": {
                "rank_system_version": RANK_SYSTEM_VERSION,
                "reason_code": "NO_ITEM_WITHIN_MASTERY_BOUNDARY",
                "candidates": candidate_details,
            },
        }

    # Graph signals are calculated only after the mastery boundary filter.
    graph_results = _graph_bonuses_for_candidates(
        bounded_candidates,
        relation_graph=relation_graph,
        anchor_kcs=graph_anchor_kcs,
    )

    scored = []

    for task, graph_details in zip(bounded_candidates, graph_results):
        base_total, details = _final_task_score(simulation, task)

        graph_bonus = graph_details["bonus"]
        total = base_total + graph_bonus

        # Preserve the existing total field as the final selection score.
        # Add separate fields so the graph contribution remains auditable.
        details["base_total"] = round(base_total, 4)
        details["graph_bonus"] = round(graph_bonus, 4)
        details["graph_details"] = graph_details
        details["total"] = round(total, 4)

        # Existing tie-breaker order remains unchanged.
        scored.append((
            total,
            details["mastery_component"],
            details["preference_component"],
            _runtime_rank(task),
            str(task.get("id", "")),
            task,
            details,
        ))

    best = max(scored, key=lambda row: row[:5])
    task = best[5]
    details = best[6]

    return {
        "task": task,
        "reason": (
            "基于 KC mastery、偏好及有限图辅助信号选择题目："
            f"mastery={details['mastery_state']}, "
            f"primary_kcs={details['primary_kcs']}, "
            f"aggregation={details['mastery_aggregation']}, "
            f"rank_runtime={details['rank_runtime']}, "
            f"m={details['mastery_component']}, "
            f"p={details['preference_component']}, "
            f"graph_bonus={details['graph_bonus']}, "
            f"graph_reason={details['graph_details']['reason_code']}, "
            f"difficulty_pref={details['difficulty_preference']}, "
            f"kc_pref={details['kc_selection_preference']}."
        ),
        "score_details": details,
    }