"""
将模拟学生 Agent 的输出转换为 Dynamic Control Policy 可使用的状态。

这是研究原型，不应把这些简单规则包装成真实能力诊断。
"""

import math
from typing import Any, Iterable, Mapping

from utils import normalize_concept


# Static state bins.
LOW_BIN = 0.40
HIGH_BIN = 0.70

# Hysteresis thresholds used when a KC already has a known state.
LOW_TO_MEDIUM = 0.45
MEDIUM_TO_LOW = 0.35
MEDIUM_TO_HIGH = 0.75
HIGH_TO_MEDIUM = 0.65

# Unknown means "insufficient evidence".
MIN_EVIDENCE_FOR_KNOWN = 2


def derive_mastery_from_agent_output(history: list[dict]) -> str:
    """兼容旧逻辑：基于近期记录给出 low/medium/high/unknown。"""
    recent = history[-3:]
    if len(recent) < MIN_EVIDENCE_FOR_KNOWN:
        return "unknown"

    scores = [_signal_from_record(item) for item in recent]
    score = sum(scores) / len(scores)
    return _state_from_score(score)


def initialize_kc_mastery(
    memory: object,
    student_id: int,
    concepts: list[str],
    time_step: int = 1,
) -> dict[str, dict[str, Any]]:
    """Build KC-specific mastery store with optional proficiency priors."""
    store: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()

    for concept in concepts:
        norm = normalize_concept(concept)
        if not norm or norm in seen:
            continue
        seen.add(norm)

        prior = memory.knowledge_proficiency.value(student_id, norm, time_step)
        if prior is None:
            store[norm] = {
                "score": None,
                "state": "unknown",
                "evidence": 0,
                "source": "missing_prior",
            }
            continue

        score = _clamp01(float(prior))
        store[norm] = {
            "score": score,
            "state": _state_from_score(score),
            "evidence": MIN_EVIDENCE_FOR_KNOWN,
            "source": "prior",
        }

    return store


def get_mastery_for_policy(
    kc_mastery: dict[str, dict[str, Any]],
    focus_concept: str,
) -> dict[str, Any]:
    """Get current mastery snapshot for the concept used in policy input."""
    concept = normalize_concept(focus_concept)
    snapshot = kc_mastery.get(concept)
    if snapshot is None:
        snapshot = {
            "score": None,
            "state": "unknown",
            "evidence": 0,
            "source": "missing_prior",
        }
        kc_mastery[concept] = snapshot

    return {
        "concept": concept,
        "score": snapshot.get("score"),
        "state": snapshot.get("state", "unknown"),
        "evidence": _evidence_value(snapshot.get("evidence", 0)),
        "source": snapshot.get("source", "unknown"),
    }


def update_kc_mastery(
    kc_mastery: dict[str, dict[str, Any]],
    concept: str,
    outcome: int,
    agent_task1: str,
    agent_task4: str,
) -> dict[str, Any]:
    """
    Update one KC mastery score/state using score bins + hysteresis + evidence.

    For stability and interpretability, single-KC updates use only the
    observed outcome signal. Agent self-reports (task1/task4) are kept in the
    signature for call-site compatibility but are not used in this update.
    """
    norm = normalize_concept(concept)
    if norm not in kc_mastery:
        kc_mastery[norm] = {
            "score": None,
            "state": "unknown",
            "evidence": 0,
            "source": "missing_prior",
        }

    prev = kc_mastery[norm]
    prev_score = prev.get("score")
    prev_state = prev.get("state", "unknown")
    prev_evidence = _evidence_value(prev.get("evidence", 0))

    _ = (agent_task1, agent_task4)
    signal = float(int(outcome))

    if prev_score is None:
        new_score = signal
    else:
        new_score = ((prev_score * prev_evidence) + signal) / (prev_evidence + 1)
    new_score = _clamp01(float(new_score))
    new_evidence = prev_evidence + 1

    if prev_state == "unknown":
        if new_evidence < MIN_EVIDENCE_FOR_KNOWN:
            new_state = "unknown"
        else:
            new_state = _state_from_score(new_score)
    else:
        new_state = _apply_hysteresis(prev_state, new_score, new_evidence)

    updated = {
        "score": new_score,
        "state": new_state,
        "evidence": new_evidence,
        "source": "prior+observed" if prev.get("source") == "prior" else "observed",
    }
    kc_mastery[norm] = updated

    return {
        "concept": norm,
        **updated,
    }




# A multi-KC question supplies weaker evidence for each tagged KC.
#
# This is a conservative demo default, not an estimate of the student's
# actual use of a particular KC.
DEFAULT_MULTI_KC_EVIDENCE = 0.25

# One multi-KC response supplies at most this much total effective evidence.
MAX_MULTI_KC_EVIDENCE_BUDGET = 1.0


def _evidence_value(value: Any) -> int | float:
    """
    Preserve fractional evidence for multi-KC updates.

    Existing whole-number evidence is returned as int for compatibility.
    """
    try:
        evidence = float(value)
    except (TypeError, ValueError):
        return 0

    if not math.isfinite(evidence) or evidence < 0:
        return 0

    if evidence.is_integer():
        return int(evidence)

    return evidence


def _normalize_primary_kcs(
    concepts: Iterable[str] | None,
) -> tuple[list[str], list[str]]:
    """
    Normalize and deduplicate primary KC names.

    The literal placeholder 'unknown' is not treated as a real KC.
    """
    reason_codes: list[str] = []

    if concepts is None:
        return [], ["MISSING_PRIMARY_KCS"]

    # Avoid treating one KC string as an iterable of characters.
    if isinstance(concepts, str):
        concepts = [concepts]
        reason_codes.append("PRIMARY_KCS_STRING_COERCED")

    normalized: list[str] = []
    seen: set[str] = set()

    for concept in concepts:
        if not isinstance(concept, str):
            if "INVALID_PRIMARY_KC" not in reason_codes:
                reason_codes.append("INVALID_PRIMARY_KC")
            continue

        norm = normalize_concept(concept)

        if not norm or norm == "unknown":
            if "INVALID_PRIMARY_KC" not in reason_codes:
                reason_codes.append("INVALID_PRIMARY_KC")
            continue

        if norm in seen:
            if "DUPLICATE_PRIMARY_KC" not in reason_codes:
                reason_codes.append("DUPLICATE_PRIMARY_KC")
            continue

        seen.add(norm)
        normalized.append(norm)

    if not normalized:
        reason_codes.append("NO_VALID_PRIMARY_KCS")

    return normalized, reason_codes


def _normalize_evidence_weights(
    concepts: list[str],
    evidence_weights: Mapping[str, float] | None,
) -> tuple[dict[str, float], list[str]]:
    """
    Resolve effective evidence for each KC.

    If no weights are supplied, each KC gets the same small fixed amount.
    This is a conservative fallback, not an inferred KC contribution.

    Explicit weights can distinguish KCs when trustworthy annotation exists.
    Their sum is capped by the total evidence budget.
    """
    reason_codes: list[str] = []

    if evidence_weights is None:
        weights = {
            concept: DEFAULT_MULTI_KC_EVIDENCE
            for concept in concepts
        }
        reason_codes.append("DEFAULT_DISCOUNTED_EVIDENCE")
    else:
        if not isinstance(evidence_weights, Mapping):
            raise TypeError("evidence_weights must be a mapping or None")

        normalized_weights: dict[str, float] = {}

        for key, value in evidence_weights.items():
            if not isinstance(key, str):
                raise ValueError("evidence_weights keys must be KC strings")

            norm = normalize_concept(key)

            if not norm or norm == "unknown":
                raise ValueError("evidence_weights contains an invalid KC")

            if norm in normalized_weights:
                raise ValueError(
                    f"Duplicate evidence weight after normalization: {norm}"
                )

            try:
                weight = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid evidence weight for KC {norm}"
                ) from exc

            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError(
                    f"Evidence weight for KC {norm} must be finite and in [0, 1]"
                )

            normalized_weights[norm] = weight

        unknown_keys = set(normalized_weights) - set(concepts)
        if unknown_keys:
            raise ValueError(
                "evidence_weights contains KCs not present in primary_kcs: "
                + ", ".join(sorted(unknown_keys))
            )

        # Missing explicit weights are not silently assigned full evidence.
        weights = {
            concept: normalized_weights.get(concept, 0.0)
            for concept in concepts
        }

        if any(concept not in normalized_weights for concept in concepts):
            reason_codes.append("MISSING_EXPLICIT_KC_WEIGHT")

        reason_codes.append("EXPLICIT_EVIDENCE_WEIGHTS")

    total = sum(weights.values())

    if total > MAX_MULTI_KC_EVIDENCE_BUDGET:
        scale = MAX_MULTI_KC_EVIDENCE_BUDGET / total
        weights = {
            concept: weight * scale
            for concept, weight in weights.items()
        }
        reason_codes.append("EVIDENCE_BUDGET_CAPPED")

    return weights, reason_codes


def update_multi_kc_mastery(
    kc_mastery: dict[str, dict[str, Any]],
    concepts: Iterable[str] | None,
    outcome: int,
    agent_task1: str = "",
    agent_task4: str = "",
    evidence_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """
    Update mastery for the primary KCs associated with one question.

    Single and multiple KCs share one unified update path.

    Single KC:
        Treated as one-KC weighted update with full evidence weight 1.0.

    Multiple KCs:
        Use the observed outcome as a shared signal. Fractional evidence
        limits the impact on each KC. Task 1 and Task 4 are not treated as
        independent KC-specific evidence.

    The function changes kc_mastery in memory. It does not persist the store
    or write a second factual record into Memory.
    """
    if outcome not in (0, 1):
        raise ValueError("outcome must be 0 or 1")

    normalized_kcs, reason_codes = _normalize_primary_kcs(concepts)

    if not normalized_kcs:
        return {
            "primary_kcs": [],
            "updates": [],
            "evidence_allocations": {},
            "total_effective_evidence": 0.0,
            "signal_method": "none",
            "reason_codes": reason_codes,
        }

    # Validate or build evidence allocations before mutating the mastery store.
    if len(normalized_kcs) == 1 and evidence_weights is None:
        allocations = {normalized_kcs[0]: 1.0}
        reason_codes.append("SINGLE_KC_FULL_EVIDENCE_DEFAULT")
    else:
        allocations, allocation_reasons = _normalize_evidence_weights(
            normalized_kcs,
            evidence_weights,
        )
        reason_codes.extend(allocation_reasons)

    signal = float(outcome)
    updates: list[dict[str, Any]] = []

    for concept in normalized_kcs:
        weight = allocations[concept]

        if weight <= 0:
            updates.append({
                "concept": concept,
                "updated": False,
                "evidence_added": 0.0,
                "reason_code": "ZERO_EVIDENCE_WEIGHT",
            })
            continue

        prev = kc_mastery.get(concept, {
            "score": None,
            "state": "unknown",
            "evidence": 0,
            "source": "missing_prior",
        })

        prev_score = prev.get("score")
        prev_state = prev.get("state", "unknown")
        prev_evidence = _evidence_value(prev.get("evidence", 0))

        if prev_score is None or prev_evidence == 0:
            # The score is provisional. The state remains unknown until
            # enough effective evidence has accumulated.
            new_score = signal
        else:
            new_score = (
                (float(prev_score) * prev_evidence) + (signal * weight)
            ) / (prev_evidence + weight)

        new_score = _clamp01(float(new_score))
        new_evidence = _evidence_value(prev_evidence + weight)

        if prev_state == "unknown":
            if new_evidence < MIN_EVIDENCE_FOR_KNOWN:
                new_state = "unknown"
            else:
                new_state = _state_from_score(new_score)
        else:
            new_state = _apply_hysteresis(
                prev_state,
                new_score,
                new_evidence,
            )

        previous_source = str(prev.get("source", ""))
        if previous_source in ("prior", "prior+observed"):
            source = "prior+observed"
        else:
            source = "observed"

        updated = {
            "score": new_score,
            "state": new_state,
            "evidence": new_evidence,
            "source": source,
        }

        kc_mastery[concept] = updated
        updates.append({
            "concept": concept,
            **updated,
            "updated": True,
            "evidence_added": weight,
            "previous_score": prev_score,
            "previous_state": prev_state,
            "previous_evidence": prev_evidence,
        })

    return {
        "primary_kcs": normalized_kcs,
        "updates": updates,
        "evidence_allocations": allocations,
        "total_effective_evidence": sum(allocations.values()),
        "signal_method": "weighted_outcome_shared_update",
        "reason_codes": reason_codes,
    }



def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _state_from_score(score: float) -> str:
    if score < LOW_BIN:
        return "low"
    if score < HIGH_BIN:
        return "medium"
    return "high"


def _apply_hysteresis(
    prev_state: str,
    score: float,
    evidence: int | float,
) -> str:
    if evidence < MIN_EVIDENCE_FOR_KNOWN:
        return "unknown"

    if prev_state == "low":
        return "medium" if score >= LOW_TO_MEDIUM else "low"

    if prev_state == "medium":
        if score >= MEDIUM_TO_HIGH:
            return "high"
        if score < MEDIUM_TO_LOW:
            return "low"
        return "medium"

    if prev_state == "high":
        return "medium" if score < HIGH_TO_MEDIUM else "high"

    return _state_from_score(score)


def _signal_from_record(item: dict[str, Any]) -> float:
    actual = int(item["outcome"])
    task4 = str(item.get("agent_task4", "")).lower()
    task1 = str(item.get("agent_task1", "")).lower()

    signal = float(actual)
    if task1 in ("yes", "no"):
        signal = (signal + (1.0 if task1 == "yes" else 0.0)) / 2.0
    if task4 in ("yes", "no"):
        signal = (signal + (1.0 if task4 == "yes" else 0.0)) / 2.0
    return _clamp01(signal)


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
