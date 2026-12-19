"""Knowledge Concept Graph 查询接口。

关系图仅提供知识点之间的关联信号：
- 图中的边不自动代表先修关系或因果关系。
- 图不能替代学生 mastery。
- 图文件缺失、为空或格式错误时，关联查询安全回退。

原有接口 concept_id、course、is_related、same_course、
sample_distractors 保持可用。
"""

import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

from utils import load_json, normalize_concept, pick_distractors


class RelationGraph:
    """Knowledge Concept Graph（KCG）查询包装。

    原有图文件：
    - kcg.json：KC ID 之间的关联边。
    - know_name_list.json：KC 名称到 ID 的映射。
    - know_course_list.json：KC 名称到课程名称的映射。

    这三个文件分别读取。缺失或格式错误的部分会退化为空数据，
    并通过 warnings 和 status() 暴露原因，不会伪造图关联。
    """

    def __init__(self, data_path: str | Path):
        data_path = Path(data_path)
        self.data_path = data_path

        self._file_status: dict[str, str] = {}
        self._file_errors: dict[str, str] = {}

        self.know_name = self._load_know_name(
            data_path / "know_name_list.json"
        )

        self.know_course = self._load_know_course(
            data_path / "know_course_list.json"
        )

        self.kcg_pairs = self._load_kcg_pairs(
            data_path / "kcg.json"
        )

        self.concepts = list(self.know_name.keys())

    def _read_json(
        self,
        path: Path,
    ) -> tuple[Any | None, bool]:
        """读取 JSON；读取失败时记录状态并回退。"""
        name = path.name

        try:
            data = load_json(path)
        except FileNotFoundError:
            self._file_status[name] = "missing"
            self._file_errors[name] = "file not found"
            warnings.warn(
                f"RelationGraph: {path} not found; "
                "the corresponding graph data is unavailable.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None, False
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            self._file_status[name] = "invalid"
            self._file_errors[name] = str(exc)
            warnings.warn(
                f"RelationGraph: failed to read {path}: {exc}. "
                "The corresponding graph data is unavailable.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None, False

        return data, True

    def _invalid_file(
        self,
        path: Path,
        reason: str,
    ) -> None:
        """记录内容格式错误，不使用该文件的部分结果。"""
        name = path.name
        self._file_status[name] = "invalid"
        self._file_errors[name] = reason

        warnings.warn(
            f"RelationGraph: invalid data in {path}: {reason}. "
            "The corresponding graph data is unavailable.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _load_know_name(self, path: Path) -> dict[str, int]:
        data, loaded = self._read_json(path)

        if not loaded:
            return {}

        if not isinstance(data, dict):
            self._invalid_file(path, "expected a JSON object")
            return {}

        result: dict[str, int] = {}

        try:
            for key, value in data.items():
                if not isinstance(key, str):
                    raise ValueError("concept names must be strings")

                concept = normalize_concept(key)

                if not concept:
                    raise ValueError("concept name cannot be empty")

                if concept in result:
                    raise ValueError(
                        f"duplicate normalized concept name: {concept}"
                    )

                result[concept] = int(value)

        except (TypeError, ValueError, OverflowError) as exc:
            self._invalid_file(path, str(exc))
            return {}

        self._file_status[path.name] = "loaded" if result else "empty"
        return result

    def _load_know_course(self, path: Path) -> dict[str, str]:
        data, loaded = self._read_json(path)

        if not loaded:
            return {}

        if not isinstance(data, dict):
            self._invalid_file(path, "expected a JSON object")
            return {}

        result: dict[str, str] = {}

        for key, value in data.items():
            if not isinstance(key, str):
                self._invalid_file(path, "concept names must be strings")
                return {}

            concept = normalize_concept(key)

            if not concept:
                self._invalid_file(path, "concept name cannot be empty")
                return {}

            if concept in result:
                self._invalid_file(
                    path,
                    f"duplicate normalized concept name: {concept}",
                )
                return {}

            # Preserve the previous interface, which converted course values
            # to strings.
            result[concept] = str(value)

        self._file_status[path.name] = "loaded" if result else "empty"
        return result

    def _load_kcg_pairs(self, path: Path) -> set[tuple[int, int]]:
        data, loaded = self._read_json(path)

        if not loaded:
            return set()

        if not isinstance(data, list):
            self._invalid_file(path, "expected a JSON array")
            return set()

        result: set[tuple[int, int]] = set()

        try:
            for index, pair in enumerate(data):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(
                        f"edge at index {index} must contain two KC IDs"
                    )

                left_id = int(pair[0])
                right_id = int(pair[1])
                result.add((left_id, right_id))

        except (TypeError, ValueError, OverflowError) as exc:
            self._invalid_file(path, str(exc))
            return set()

        self._file_status[path.name] = "loaded" if result else "empty"
        return result

    def status(self) -> dict[str, Any]:
        """返回图加载状态，供日志、UI 和后续推荐逻辑使用。

        available=True 表示：
        - 名称到 ID 的映射非空；
        - 边集合非空。

        这只表示图数据可供查询，不证明图稳定、准确或具有因果意义。
        即使 available=True，某个具体 KC 也可能不在映射中，
        或没有可查询的关联边。
        """
        name_status = self._file_status.get(
            "know_name_list.json",
            "missing",
        )
        graph_status = self._file_status.get(
            "kcg.json",
            "missing",
        )

        available = bool(self.know_name and self.kcg_pairs)

        if available:
            reason_code = "GRAPH_AVAILABLE"
        elif name_status == "invalid" or graph_status == "invalid":
            reason_code = "GRAPH_DATA_INVALID"
        elif name_status == "missing" or graph_status == "missing":
            reason_code = "GRAPH_DATA_MISSING"
        else:
            reason_code = "GRAPH_DATA_EMPTY"

        return {
            "available": available,
            "reason_code": reason_code,
            "edge_count": len(self.kcg_pairs),
            "concept_count": len(self.know_name),
            "files": dict(self._file_status),
            "errors": dict(self._file_errors),
        }

    def concept_id(self, concept: str) -> int | None:
        return self.know_name.get(normalize_concept(concept))

    def course(self, concept: str) -> str | None:
        return self.know_course.get(normalize_concept(concept))

    def is_related(self, left: str, right: str) -> bool:
        """查询两个 KC 是否有图边；图不可用或 KC 未知时返回 False。

        False 只表示未查到边，不代表两者一定无关。
        为兼容旧行为，查询时不区分边的方向。
        """
        left_id = self.concept_id(left)
        right_id = self.concept_id(right)

        if left_id is None or right_id is None:
            return False

        return (
            (left_id, right_id) in self.kcg_pairs
            or (right_id, left_id) in self.kcg_pairs
        )

    def related_concepts(
        self,
        concept: str,
        candidates: Iterable[str] | None = None,
    ) -> list[str]:
        """返回候选 KC 中与给定 KC 有图边的名称。

        - candidates=None：从名称映射中的全部 KC 查询。
        - candidates=[]：返回空列表，不查询全部 KC。
        - 结果按输入顺序去重。
        - 图不可用时返回空列表。
        - 图边只表示关联，不解释为先修关系。
        """
        if not self.status()["available"]:
            return []

        if not isinstance(concept, str):
            return []

        target = normalize_concept(concept)

        if not target or self.concept_id(target) is None:
            return []

        if candidates is None:
            candidates = self.concepts
        elif isinstance(candidates, str):
            candidates = [candidates]

        related: list[str] = []
        seen: set[str] = set()

        for candidate in candidates:
            if not isinstance(candidate, str):
                continue

            norm = normalize_concept(candidate)

            if not norm or norm == target or norm in seen:
                continue

            seen.add(norm)

            if self.is_related(target, norm):
                related.append(norm)

        return related

    def same_course(self, left: str, right: str) -> bool:
        """保留旧的同课程查询行为，与图边查询分开。"""
        left_course = self.course(left)

        return (
            left_course is not None
            and left_course == self.course(right)
        )

    def sample_distractors(
        self,
        true_concept: str,
        k: int = 2,
        seed: int | None = None,
    ) -> list[str]:
        """从已加载的 KC 名称中抽取干扰项。

        名称映射不可用时返回空列表，不凭空制造 KC。
        """
        return pick_distractors(
            true_concept,
            self.concepts,
            k=k,
            seed=seed,
        )


def normalize_kcg_pairs(
    raw_pairs: Iterable[Sequence[Any]],
) -> list[list[int]]:
    """保留原有的图边转换接口。"""
    out: list[list[int]] = []

    for pair in raw_pairs:
        if len(pair) != 2:
            continue

        out.append([int(pair[0]), int(pair[1])])

    return out