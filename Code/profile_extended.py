from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import DATA_PATH
from utils import load_json, normalize_concept


ACTIVITY_MEAN = 0.039885658914728686
DIVERSITY_MEAN = 0.06271615720524018


@dataclass(frozen=True)
class LearnerProfileValues:
    """
    Agent4Edu 原有的六个画像字段。
    """

    user_id: int
    activity_ratio: float
    diversity_ratio: float
    preference: str
    success_rate_value: float
    ability_value: float


@dataclass(frozen=True)
class KnowledgeProfile:
    """
    一个知识点的历史表现和可选的掌握度估计。

    历史正确率不等同于真实掌握度。
    没有掌握度估计时，proficiency 保持 None。
    """

    concept_name: str

    # 可选的知识点 ID
    concept_id: int | None = None

    # 历史答题统计
    attempts: int = 0
    correct: int = 0

    # 可选的模型估计，范围为 0–1；未知时为 None
    proficiency: float | None = None

    # 分别标明历史统计和掌握度估计的来源
    history_source: str = "unknown"
    proficiency_source: str = "unknown"

    def __post_init__(self):
        if self.attempts < 0:
            raise ValueError("attempts cannot be negative")

        if self.correct < 0 or self.correct > self.attempts:
            raise ValueError("correct must be between 0 and attempts")

        if self.proficiency is not None:
            if not 0.0 <= self.proficiency <= 1.0:
                raise ValueError("proficiency must be between 0 and 1")

    @property
    def correct_rate(self) -> float | None:
        if self.attempts == 0:
            return None

        return self.correct / self.attempts


@dataclass(frozen=True)
class ConfidenceProfile:
    """
    模拟学生报告作答信心的行为设定。

    这不是系统已经观察到的 calibration。
    例如 tendency='overestimate' 是模拟假设，
    不代表真实学生一定过度自信。
    """

    # 例如：unknown、roughly_aligned、overestimate、underestimate
    tendency: str = "unknown"

    # 对该模拟倾向的补充说明
    description: str = ""

    # 例如：assumption、observed_data
    source: str = "unknown"


@dataclass(frozen=True)
class TaskSelectionProfile:
    """
    模拟学生在有选择权时如何选择任务。

    知识水平与任务选择行为分开描述：
    知识弱不自动意味着不会选题。
    """

    # 例如：practice_weak_topics、prefer_challenge、unknown
    preference: str = "unknown"

    # 新版两轴偏好（可选）：难度偏好
    difficulty_preference: str = ""

    # 新版两轴偏好（可选）：KC 选择偏好
    kc_selection_preference: str = ""

    # 学生是否倾向考虑当前学习需求。
    # None 表示未设定，不表示不会考虑。
    considers_learning_needs: bool | None = None

    # 学生是否倾向考虑先修条件。
    # None 表示未设定，不表示不会考虑。
    considers_prerequisites: bool | None = None

    # 其他选题行为说明
    description: str = ""

    # 例如：assumption、observed_data
    source: str = "unknown"


@dataclass(frozen=True)
class SimulationProfile:
    """
    供模拟学生使用的扩展画像。

    此处保存学生模拟器的内部设定，不应直接作为
    policy 对学生状态的已观察结论。
    """

    simulation_id: str

    knowledge: tuple[KnowledgeProfile, ...] = field(
        default_factory=tuple
    )

    confidence: ConfidenceProfile = field(
        default_factory=ConfidenceProfile
    )

    task_selection: TaskSelectionProfile = field(
        default_factory=TaskSelectionProfile
    )


class Profile:
    """
    Learner Profile module.

    保留 Agent4Edu 原始六字段，同时支持可选的模拟扩展画像。
    原来的 Profile(student_id, data_path) 调用方式仍然有效。
    """

    def __init__(
        self,
        agent_id: int,
        data_path: str | Path | None = None,
        *,
        simulation: SimulationProfile | None = None,
    ):
        path = Path(data_path or DATA_PATH) / "profile.json"
        data = load_json(path)

        raw = data.get(str(agent_id))
        if raw is None:
            raise KeyError(
                f"No profile for agent/student id {agent_id} in {path}"
            )

        parts = str(raw).strip().split("\t")
        if len(parts) < 6:
            raise ValueError(
                f"Profile row must contain six tab-separated fields: {raw!r}"
            )

        # 原有六字段：保持不变
        self.values = LearnerProfileValues(
            user_id=int(float(parts[0])),
            activity_ratio=float(parts[1]),
            diversity_ratio=float(parts[2]),
            preference=normalize_concept(parts[3]),
            success_rate_value=float(parts[4]),
            ability_value=float(parts[5]),
        )

        # 新增的模拟画像；不提供时不影响原有 demo
        self.simulation = simulation

    def activity(self) -> str:
        return (
            "high"
            if self.values.activity_ratio > ACTIVITY_MEAN
            else "low"
        )

    def diversity(self) -> str:
        return (
            "high"
            if self.values.diversity_ratio > DIVERSITY_MEAN
            else "low"
        )

    def preference(self) -> str:
        return self.values.preference

    def success_rate(self) -> str:
        ar = self.values.success_rate_value

        if ar > 0.6:
            return "high"
        if ar > 0.3:
            return "medium"
        return "low"

    def ability(self) -> str:
        ab = self.values.ability_value

        if ab > 0.5:
            return "good"
        if ab > 0.4:
            return "common"
        return "poor"

    def knowledge_for(
        self,
        concept_name: str,
    ) -> KnowledgeProfile | None:
        """
        按知识点名称查找扩展画像。

        未提供或未找到时返回 None，不推断学生能力。
        """
        if self.simulation is None:
            return None

        target = normalize_concept(concept_name)

        for knowledge in self.simulation.knowledge:
            if normalize_concept(knowledge.concept_name) == target:
                return knowledge

        return None

    def build_prompt(self) -> str:
        """
        生成原始学生画像。

        如果提供了 SimulationProfile，再追加知识点历史和
        人为设定的模拟行为特征。
        """
        tips_act = {
            "high": (
                "you maintain a high level of online exercise activity "
                "and practice frequently"
            ),
            "low": (
                "you practice less regularly and with lower enthusiasm"
            ),
        }

        tips_div = {
            "high": "you explore diverse knowledge categories",
            "low": "you focus on limited knowledge categories",
        }

        act = self.activity()
        div = self.diversity()

        # 保留原 Agent4Edu prompt
        prompt = (
            "You are a high school student engaging in self-directed "
            "exercising on an online learning platform. "
            f"During online study, you exhibit {act} activity, "
            f"which means {tips_act[act]}. "
            f"You have {div} knowledge diversity, "
            f"which means {tips_div[div]}. "
            "The knowledge concept you practice most often is: "
            f"{self.preference()}. "
            f"Your success rate is {self.success_rate()}. "
            f"You possess {self.ability()} analytical and "
            "problem-solving skills."
        )

        if self.simulation is None:
            return prompt

        sections = [prompt]

        # 各知识点历史和可选掌握度估计
        if self.simulation.knowledge:
            lines = [
                "Your initial knowledge information by concept:"
            ]

            for item in self.simulation.knowledge:
                if item.attempts > 0:
                    history = (
                        f"{item.correct} correct out of "
                        f"{item.attempts} recorded attempts"
                    )
                else:
                    history = "no recorded attempts"

                if item.proficiency is None:
                    proficiency = "unknown"
                else:
                    proficiency = f"{item.proficiency:.2f}"

                lines.append(
                    f"- {item.concept_name}: {history}; "
                    f"estimated proficiency: {proficiency}."
                )

            lines.append(
                "Recorded performance is not the same as guaranteed mastery."
            )

            sections.append("\n".join(lines))

        confidence = self.simulation.confidence
        selection = self.simulation.task_selection

        # 行为属性是模拟设定，不是系统已验证的事实
        behavior_lines = [
            "For this simulation, use the following student behavior settings:"
        ]

        behavior_lines.append(
            f"- Confidence tendency: {confidence.tendency}."
        )
        if confidence.description:
            behavior_lines.append(
                f"  {confidence.description}"
            )

        behavior_lines.append(
            f"- Task selection preference: {selection.preference}."
        )

        if selection.considers_learning_needs is not None:
            behavior_lines.append(
                "- Considers current learning needs when selecting: "
                f"{selection.considers_learning_needs}."
            )

        if selection.considers_prerequisites is not None:
            behavior_lines.append(
                "- Considers prerequisites when selecting: "
                f"{selection.considers_prerequisites}."
            )

        if selection.description:
            behavior_lines.append(
                f"  {selection.description}"
            )

        sections.append("\n".join(behavior_lines))

        return "\n\n".join(sections)

def load_simulation_profile(
    path: str | Path,
    simulation_id: str,
) -> tuple[int, SimulationProfile]:
    """
    从扩展画像 JSON 中读取指定的模拟画像。

    返回：
        基础学生 ID，以及重建后的 SimulationProfile 对象。
    """
    path = Path(path)
    data = load_json(path)

    if simulation_id not in data:
        raise KeyError(
            f"Simulation {simulation_id!r} not found in {path}"
        )

    entry = data[simulation_id]
    base_student_id = int(entry["base_student_id"])
    simulation_data = entry["simulation"]

    if simulation_data["simulation_id"] != simulation_id:
        raise ValueError(
            "Simulation ID in the entry does not match its JSON key."
        )

    knowledge = tuple(
        KnowledgeProfile(**item)
        for item in simulation_data.get("knowledge", [])
    )

    confidence = ConfidenceProfile(
        **simulation_data.get("confidence", {})
    )

    task_selection = TaskSelectionProfile(
        **simulation_data.get("task_selection", {})
    )

    simulation = SimulationProfile(
        simulation_id=simulation_id,
        knowledge=knowledge,
        confidence=confidence,
        task_selection=task_selection,
    )

    return base_student_id, simulation