import math
import random
from pathlib import Path
from typing import Any
import copy
import json
import os
import tempfile

from config import SIM_PARAMS
from tools.knowledge_proficiency import KnowledgeProficiency
from tools.relation_graph import RelationGraph
from utils import normalize_concept


class Memory:
    """Memory module aligned with the paper pipeline.

    It contains factual memory, short-term memory, long-term memory, KCG-based
    memory reinforcement, forgetting, and reflection support.
    """

    def __init__(self, student_id: int, data_path: str | Path):
        self.student_id = int(student_id)
        self.factual: list[list[Any]] = []
        self.short: list[list[Any]] = []
        self.long: dict[str, list[Any]] = {
            "significant_facts": [],
            "learning_status": [],
            "knowledge_proficiency": [],
            "practiced_knowledge": [],
        }
        self.threshold = int(SIM_PARAMS["long_term_thresh"])
        self.short_size = int(SIM_PARAMS["short_term_size"])
        self.forget_lambda = float(SIM_PARAMS["forget_lambda"])
        self.relation_graph = RelationGraph(data_path)
        self.knowledge_proficiency = KnowledgeProficiency(data_path)


        # DADC/demo mastery state is stored separately from the original
        # factual, short-term and long-term memory structures.
        #
        # It is not a DNeuralCDM prediction and is not automatically persisted.
        self.kc_mastery: dict[str, dict[str, Any]] = {}
        self.kc_evidence_events: list[dict[str, Any]] = []

    
    def get_kc_mastery(self) -> dict[str, dict[str, Any]]:
        """
        Return a copy of the current KC mastery store.

        Callers must use set_kc_mastery() to commit changes back to Memory.
        """
        return copy.deepcopy(self.kc_mastery)

    def set_kc_mastery(
        self,
        mastery: dict[str, dict[str, Any]],
    ) -> None:
        """
        Replace the current KC mastery store with a copy.

        This does not modify KnowledgeProficiency or the original memory
        records, and it does not write a file automatically.
        """
        if not isinstance(mastery, dict):
            raise TypeError("mastery must be a dict")

        for concept, snapshot in mastery.items():
            if not isinstance(concept, str) or not concept.strip():
                raise ValueError("mastery keys must be non-empty KC strings")

            if not isinstance(snapshot, dict):
                raise ValueError(
                    f"mastery snapshot for {concept!r} must be a dict"
                )

        self.kc_mastery = copy.deepcopy(mastery)

    def record_kc_evidence(
        self,
        *,
        exercise_id: str | int | None,
        step: int,
        outcome: int,
        update_result: dict[str, Any],
    ) -> None:
        """
        Record one question-level multi-KC update event.

        This is metadata about the mastery update. It intentionally does not
        call reinforce() or write_without_reinforcement(): Action already
        writes the original factual record for the question.

        The caller is responsible for calling this method only once per
        completed question.
        """
        if outcome not in (0, 1):
            raise ValueError("outcome must be 0 or 1")

        if not isinstance(step, int) or step < 1:
            raise ValueError("step must be a positive integer")

        if not isinstance(update_result, dict):
            raise TypeError("update_result must be a dict")

        event = {
            "exercise_id": (
                str(exercise_id) if exercise_id is not None else None
            ),
            "step": step,
            "outcome": int(outcome),
            "primary_kcs": copy.deepcopy(
                update_result.get("primary_kcs", [])
            ),
            "updates": copy.deepcopy(
                update_result.get("updates", [])
            ),
            "evidence_allocations": copy.deepcopy(
                update_result.get("evidence_allocations", {})
            ),
            "total_effective_evidence": update_result.get(
                "total_effective_evidence",
                0.0,
            ),
            "signal_method": update_result.get("signal_method", "unknown"),
            "reason_codes": copy.deepcopy(
                update_result.get("reason_codes", [])
            ),
        }

        self.kc_evidence_events.append(event)

    def get_kc_evidence_events(self) -> list[dict[str, Any]]:
        """Return a copy of the question-level KC evidence events."""
        return copy.deepcopy(self.kc_evidence_events)

    def save_kc_state(self, path: str | Path) -> None:
        """
        Persist the separate KC mastery state and evidence events as JSON.

        The caller must choose a path scoped to the intended student and
        simulation/run. This method replaces that file; it does not merge
        concurrent writes.
        """
        path = Path(path)

        payload = {
            "schema_version": 1,
            "student_id": self.student_id,
            "kc_mastery": self.get_kc_mastery(),
            "kc_evidence_events": self.get_kc_evidence_events(),
        }

        # Serialize before touching the target file, so non-JSON-compatible
        # values and NaN/Infinity fail without overwriting existing data.
        text = json.dumps(
            payload,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = None

        try:
            # Use the same directory so os.replace() stays on the same
            # filesystem under normal local filesystem configurations.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(text)
                temp_file.write("\n")

            os.replace(temp_path, path)
            temp_path = None

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def load_kc_state(self, path: str | Path) -> bool:
        """
        Load separately persisted KC state.

        Returns False if the file does not exist. Invalid JSON, unsupported
        schemas and student-ID mismatches raise an error rather than silently
        replacing current memory.
        """
        path = Path(path)

        if not path.exists():
            return False

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise ValueError("KC state file must contain a JSON object")

        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported KC state schema version")

        if payload.get("student_id") != self.student_id:
            raise ValueError(
                "KC state student_id does not match this Memory instance"
            )

        mastery = payload.get("kc_mastery")
        events = payload.get("kc_evidence_events")

        if not isinstance(mastery, dict):
            raise ValueError("kc_mastery must be a JSON object")

        if not isinstance(events, list):
            raise ValueError("kc_evidence_events must be a JSON list")

        if any(not isinstance(event, dict) for event in events):
            raise ValueError("each KC evidence event must be a JSON object")

        # Validate and copy mastery before replacing the event list.
        self.set_kc_mastery(mastery)
        self.kc_evidence_events = copy.deepcopy(events)

        return True





    def retrieve_short(self) -> list[list[Any]]:
        self.short = self.factual[-self.short_size:]
        return self.short

    def retrieve_long(self, current_concept: str | None = None, time_step: int = 1) -> dict[str, Any]:
        concepts = list(self.long["practiced_knowledge"])
        if current_concept:
            concepts.append(normalize_concept(current_concept))
        kp = self._proficiency_context(concepts, time_step)
        self.long["knowledge_proficiency"] = kp
        return {
            "significant_facts": self.long["significant_facts"],
            "learning_status": self.long["learning_status"],
            "knowledge_proficiency": kp,
            "practiced_knowledge": self.long["practiced_knowledge"],
        }

    def _proficiency_context(self, concepts: list[str], time_step: int) -> list[dict[str, Any]]:
        seen: set[str] = set()
        context: list[dict[str, Any]] = []
        for concept in concepts:
            norm = normalize_concept(concept)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            value = self.knowledge_proficiency.value(self.student_id, norm, max(0, time_step - 2))
            context.append({"concept": norm, "value": value, "level": self.knowledge_proficiency.tier(value)})
        return context

    def similarity_by_kcg(self, record: list[Any]) -> list[int]:
        sim: list[int] = []
        current = normalize_concept(record[1])
        for memory_element in self.factual:
            previous = normalize_concept(memory_element[1])
            if self.relation_graph.is_related(current, previous):
                sim.append(1)
            elif self.relation_graph.same_course(current, previous) and random.random() > 0.8:
                sim.append(1)
            else:
                sim.append(0)
        return sim

    def reinforce(self, record: list[Any]) -> list[int]:
        sim_list = self.similarity_by_kcg(record)
        for i, sim in enumerate(sim_list):
            self.factual[i][3] += sim

        max_count = max([r[3] for r in self.factual] + [1])
        self.factual.append([record[0], normalize_concept(record[1]), int(record[2]), max_count])
        self._promote_to_long_term()
        return sim_list

    def write_without_reinforcement(self, record: list[Any]) -> None:
        self.factual.append([record[0], normalize_concept(record[1]), int(record[2]), 1])
        self._promote_to_long_term()

    def _promote_to_long_term(self) -> None:
        existing = {fact[-1] for fact in self.long["significant_facts"] if fact}
        for idx, rec in enumerate(self.factual):
            fact_id = idx + 1
            if rec[3] >= self.threshold and fact_id not in existing:
                promoted = list(rec) + [fact_id]
                self.long["significant_facts"].append(promoted)
                rec[3] = 1

    def forget(self, time_step: int) -> None:
        kept: list[Any] = []
        for fact in self.long["significant_facts"]:
            fact_id = int(fact[-1])
            if 1 / (1 + math.exp(-(time_step - fact_id))) <= self.forget_lambda:
                kept.append(fact)
            else:
                factual_index = fact_id - 1
                if 0 <= factual_index < len(self.factual):
                    self.factual[factual_index][3] = 1
        self.long["significant_facts"] = kept

    def update_practiced_knowledge(self, concept: str) -> None:
        concept = normalize_concept(concept)
        if concept and concept not in self.long["practiced_knowledge"]:
            self.long["practiced_knowledge"].append(concept)

    def write_long_summary(self, summary: str) -> None:
        if summary:
            self.long["learning_status"].append(summary)

    def reflect_corrective(self, practice: dict[str, Any], ans: dict[str, str]) -> str:
        fb = ""
        true_concept = normalize_concept(practice["know_name"])
        pred_concept = normalize_concept(ans.get("task2", ""))
        if true_concept != pred_concept:
            fb += (
                "The knowledge tested by this question is "
                f"{true_concept} but you wrongly think the knowledge is "
                f"{pred_concept or 'unknown knowledge'}.\n"
            )
        pred_correct = normalize_concept(ans.get("task4", ""))
        true_score = int(practice.get("score", 0))
        if pred_correct != "yes" and true_score == 1:
            fb += "You thought you could not solve this problem correctly, but in fact, you will solve it correctly.\n"
        if pred_correct != "no" and true_score == 0:
            fb += "You thought you could solve this problem correctly, but in fact, you do not answer it correctly.\n"
        return fb

    @staticmethod
    def reflection_instruction(corrective: str) -> str:
        return (
            (corrective or "")
            + "\nYou should directly output your reflection and summarize your # Learning Status # within 500 words "
            + "based on your # profile #, # short-term memory #, # long-term memory # and previous # Learning Status #. "
            + "Do not output any other information."
        )
