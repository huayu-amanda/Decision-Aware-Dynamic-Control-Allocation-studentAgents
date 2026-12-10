import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import SIMULATION_PROFILES

from utils import (
    infer_dataset_shape,
    load_json,
    normalize_concept,
    read_config_numbers,
    save_json,
)
from profile_extended import (
    ConfidenceProfile,
    KnowledgeProfile,
    SimulationProfile,
    TaskSelectionProfile,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build original and/or extended learner profiles."
    )

    p.add_argument(
        "--logs",
        type=Path,
        required=True,
        help="Input stu_logs.json",
    )

    # 原有参数：仍然可以使用原命令生成 profile.json
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for the original profile.json",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="config.txt with stu, exer, know",
    )
    p.add_argument(
        "--irt-ability",
        type=Path,
        default=None,
        help="IRT ability npy",
    )
    p.add_argument(
        "--ability-index-offset",
        type=int,
        default=0,
        help="Array index = user_id + offset",
    )
    p.add_argument(
        "--default-ability",
        type=float,
        default=0.5,
        help="Ability value used if --irt-ability is missing",
    )

    # 新增参数
    p.add_argument(
        "--base-profile",
        type=Path,
        default=None,
        help=(
            "Existing profile.json to use when building extended profiles. "
            "Its contents will not be rewritten."
        ),
    )
    p.add_argument(
        "--simulation-config",
        type=Path,
        default=None,
        help="JSON configuration for simulated students",
    )
    p.add_argument(
        "--extended-output",
        type=Path,
        default=None,
        help="Output path for extended simulation profiles",
    )

    args = p.parse_args()

    if args.output is None and args.extended_output is None:
        p.error("Provide --output and/or --extended-output.")

    if args.simulation_config is not None:
        simulation_config = load_json(args.simulation_config)
    else:
        simulation_config = {"simulations": SIMULATION_PROFILES}

    if args.extended_output and not (args.base_profile or args.output):
        p.error(
            "Extended profiles require --base-profile "
            "or a newly generated --output."
        )

    # 防止输出覆盖输入文件或两个输出互相覆盖
    input_paths = [
        path
        for path in (
            args.logs,
            args.config,
            args.irt_ability,
            args.base_profile,
            args.simulation_config,
        )
        if path is not None
    ]
    output_paths = [
        path
        for path in (args.output, args.extended_output)
        if path is not None
    ]

    for output_path in output_paths:
        if any(output_path.resolve() == path.resolve() for path in input_paths):
            p.error(f"Output must not overwrite an input: {output_path}")

    if (
        len(output_paths) == 2
        and output_paths[0].resolve() == output_paths[1].resolve()
    ):
        p.error("--output and --extended-output must be different files.")

    return args


def build_profiles(
    logs_path: Path,
    config_path: Path | None,
    ability_path: Path | None,
    ability_index_offset: int,
    default_ability: float,
):
    """原有六字段画像的构建逻辑。"""
    students = load_json(logs_path)

    if config_path:
        _, exer_n, know_n = read_config_numbers(config_path)
    else:
        _, exer_n, know_n = infer_dataset_shape(students)

    ability = np.load(ability_path) if ability_path else None
    profiles = {}

    for row in students:
        user_id = int(row["user_id"])
        logs = list(row.get("logs", []))
        log_num = len(logs)

        activity = log_num / max(exer_n, 1)

        concepts = [int(log.get("knowledge_code", 0)) for log in logs]
        diversity = len(set(concepts)) / max(know_n, 1)

        names = [
            normalize_concept(
                log.get("know_name", log.get("knowledge_code", ""))
            )
            for log in logs
        ]
        preference = Counter(names).most_common(1)[0][0] if names else ""

        success_rate = (
            sum(int(log.get("score", 0)) for log in logs)
            / max(log_num, 1)
        )

        ability_value = default_ability

        if ability is not None:
            idx = user_id + ability_index_offset

            if 0 <= idx < len(ability):
                ability_value = float(
                    np.asarray(ability[idx]).reshape(-1)[0]
                )
            elif 0 <= user_id - 1 < len(ability):
                ability_value = float(
                    np.asarray(ability[user_id - 1]).reshape(-1)[0]
                )

        profiles[str(user_id)] = (
            f"{user_id}\t{activity}\t{diversity}\t"
            f"{preference}\t{success_rate}\t{ability_value}\n"
        )

    return profiles


def build_knowledge_history(logs_path: Path) -> dict[str, list[dict]]:
    """
    按学生、知识点统计答题历史。

    输出是历史统计，不把正确率当成掌握度。
    仅统计有知识点 ID、名称以及 0/1 score 的记录。
    """
    students = load_json(logs_path)
    histories = {}

    for row in students:
        user_id = str(int(row["user_id"]))

        if user_id in histories:
            raise ValueError(f"Duplicate user_id in logs: {user_id}")

        concepts = {}

        for log in row.get("logs", []):
            concept_id = log.get("knowledge_code")
            raw_name = log.get("know_name")
            score = log.get("score")

            if concept_id is None or not raw_name or score not in (0, 1):
                continue

            concept_id = int(concept_id)
            concept_name = normalize_concept(raw_name)

            if not concept_name:
                continue

            if concept_id not in concepts:
                concepts[concept_id] = {
                    "concept_id": concept_id,
                    "concept_name": concept_name,
                    "attempts": 0,
                    "correct": 0,
                }
            elif concepts[concept_id]["concept_name"] != concept_name:
                raise ValueError(
                    f"Student {user_id}: knowledge_code {concept_id} "
                    "has conflicting concept names."
                )

            concepts[concept_id]["attempts"] += 1
            concepts[concept_id]["correct"] += int(score)

        histories[user_id] = list(concepts.values())

    return histories


def build_extended_profiles(
    logs_path: Path,
    base_profiles: dict,
    simulation_config: dict,
) -> dict:
    """
    构建与 profile_extended.py 中数据类匹配的模拟画像。

    输出按 simulation_id 索引。每条记录包含：
    - base_student_id：原始学生 ID
    - simulation：可用于重建 SimulationProfile 的数据
    """
    histories = build_knowledge_history(logs_path)
    simulations = simulation_config.get("simulations")

    if not isinstance(simulations, list) or not simulations:
        raise ValueError(
            "simulation config must contain a non-empty 'simulations' list."
        )

    result = {}

    for config in simulations:
        simulation_id = config.get("simulation_id")
        if not isinstance(simulation_id, str) or not simulation_id.strip():
            raise ValueError("Each simulation needs a non-empty simulation_id.")

        if simulation_id in result:
            raise ValueError(f"Duplicate simulation_id: {simulation_id}")

        student_id = int(config["base_student_id"])
        student_key = str(student_id)

        if student_key not in base_profiles:
            raise ValueError(
                f"Student {student_id} not found in the base profile.json."
            )

        if student_key not in histories:
            raise ValueError(
                f"Student {student_id} not found in {logs_path}."
            )

        # 可选掌握度估计：
        # {"知识点ID": {"value": 0.7, "source": "模型名称或文件"}}
        proficiency_config = config.get("proficiency", {})
        if not isinstance(proficiency_config, dict):
            raise ValueError("proficiency must be an object keyed by concept ID.")

        history_items = histories[student_key]
        known_concept_ids = {str(item["concept_id"]) for item in history_items}
        unknown_ids = set(proficiency_config) - known_concept_ids

        if unknown_ids:
            raise ValueError(
                f"{simulation_id}: proficiency contains concept IDs "
                f"not present in the selected history: {sorted(unknown_ids)}"
            )

        knowledge = []

        for item in history_items:
            concept_key = str(item["concept_id"])
            estimate = proficiency_config.get(concept_key)

            if estimate is None:
                proficiency = None
                proficiency_source = "unknown"
            else:
                if not isinstance(estimate, dict):
                    raise ValueError(
                        f"{simulation_id}: proficiency for {concept_key} "
                        "must contain value and source."
                    )

                proficiency = estimate.get("value")
                proficiency_source = estimate.get("source")

                if proficiency is None or not proficiency_source:
                    raise ValueError(
                        f"{simulation_id}: proficiency for {concept_key} "
                        "requires a value and source."
                    )

                proficiency = float(proficiency)

            # KnowledgeProfile 自身会检查 attempts、correct 和 proficiency
            knowledge.append(
                KnowledgeProfile(
                    concept_name=item["concept_name"],
                    concept_id=item["concept_id"],
                    attempts=item["attempts"],
                    correct=item["correct"],
                    proficiency=proficiency,
                    history_source=str(logs_path),
                    proficiency_source=proficiency_source,
                )
            )

        confidence_config = config.get("confidence", {})
        selection_config = config.get("task_selection", {})

        if not isinstance(confidence_config, dict):
            raise ValueError("confidence must be an object.")

        if not isinstance(selection_config, dict):
            raise ValueError("task_selection must be an object.")

        for key in ("considers_learning_needs", "considers_prerequisites"):
            value = selection_config.get(key)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{key} must be true, false, or null.")

        # 此配置中的行为特征是人为模拟假设，不冒充观测结果。
        confidence = ConfidenceProfile(
            tendency=confidence_config.get("tendency", "unknown"),
            description=confidence_config.get("description", ""),
            source="assumption" if confidence_config else "unknown",
        )

        task_selection = TaskSelectionProfile(
            preference=selection_config.get("preference", "unknown"),
            considers_learning_needs=selection_config.get(
                "considers_learning_needs"
            ),
            considers_prerequisites=selection_config.get(
                "considers_prerequisites"
            ),
            description=selection_config.get("description", ""),
            source="assumption" if selection_config else "unknown",
        )

        simulation = SimulationProfile(
            simulation_id=simulation_id,
            knowledge=tuple(knowledge),
            confidence=confidence,
            task_selection=task_selection,
        )

        result[simulation_id] = {
            "base_student_id": student_id,
            "simulation": asdict(simulation),
        }

    return result


def main():
    args = parse_args()
    generated_profiles = None

    # 保留原有构建功能
    if args.output is not None:
        generated_profiles = build_profiles(
            args.logs,
            args.config,
            args.irt_ability,
            args.ability_index_offset,
            args.default_ability,
        )
        save_json(args.output, generated_profiles)
        print(
            f"Saved {len(generated_profiles)} original profiles "
            f"to {args.output}"
        )

    # 新增：构建完整扩展画像
    if args.extended_output is not None:
        if args.base_profile is not None:
            base_profiles = load_json(args.base_profile)
        else:
            base_profiles = generated_profiles

        if args.simulation_config is not None:
            simulation_config = load_json(args.simulation_config)
        else:
            simulation_config = {"simulations": SIMULATION_PROFILES}

        extended_profiles = build_extended_profiles(
            args.logs,
            base_profiles,
            simulation_config,
        )

        save_json(args.extended_output, extended_profiles)
        print(
            f"Saved {len(extended_profiles)} extended profiles "
            f"to {args.extended_output}"
        )


if __name__ == "__main__":
    main()