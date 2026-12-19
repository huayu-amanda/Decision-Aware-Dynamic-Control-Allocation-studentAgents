"""
Streamlit 双学生动态控制分配演示界面。

读取 pilot_demo 的回放日志和完整 Python题库，以逐步方式展示：
- 学生画像和行为差异
- 当前题目与候选任务
- Agent 的四项任务输出
- Learner state 与 control allocation
- 控制权随步骤变化的时间线
"""

import json
from pathlib import Path

import streamlit as st

from pilot_demo_DADC import run_agent
from profile_extended import (
    ConfidenceProfile,
    KnowledgeProfile,
    SimulationProfile,
    TaskSelectionProfile,
    load_simulation_profile,
)
from python_task_source import load_python_tasks
from student_state_adapter import _normalize_primary_kcs
from utils import save_json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_SOURCE_DIR = PROJECT_ROOT / "datasource"
PRESET_PROFILE_PATH = (
    PROJECT_ROOT
    / "Code"
    / "generated_profiles"
    / "extended_profiles_DADC.json"
)
DEFAULT_RESULT_DIR = PROJECT_ROOT / "Code" / "pilot_demo_DADC"
CUSTOM_BASE_STUDENT_ID = 9


def apply_global_zoom_out() -> None:
    # Improve readability: keep full scale and enlarge common UI text.
    st.markdown(
        """
        <style>
        html,
        body,
        [class*="st-"] {
            font-size: 17px !important;
            line-height: 1.55 !important;
        }

        [data-testid="stSidebar"] * {
            font-size: 16px !important;
        }

        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"] {
            font-size: 16px !important;
        }

        input,
        textarea,
        .stSelectbox div[data-baseweb="select"],
        .stMultiSelect div[data-baseweb="select"],
        .stNumberInput input,
        .stSlider,
        .stRadio,
        .stCheckbox {
            font-size: 16px !important;
        }

        h1 {
            font-size: 2rem !important;
        }

        h2 {
            font-size: 1.65rem !important;
        }

        h3 {
            font-size: 1.35rem !important;
        }

        h4 {
            font-size: 1.2rem !important;
        }

        .group-panel {
            border: 1px solid #dfe4ea;
            border-radius: 12px;
            padding: 14px 16px;
            margin: 14px 0;
        }

        .group-panel.config-panel {
            background: #f7fbff;
            border-color: #d7e5f5;
        }

        .group-panel.results-panel {
            background: #fffaf3;
            border-color: #ecdcc6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=1)
def load_summary(summary_name: str) -> dict:
    summary_path = PROJECT_ROOT / "Code" / summary_name / "summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


@st.cache_data(ttl=1)
def load_tasks() -> dict:
    tasks = {}

    for path in sorted(TASK_SOURCE_DIR.glob("python_*_tasks.json")):
        data = json.loads(path.read_text(encoding="utf-8"))

        for question in data.get("questions", []):
            tasks[str(question["id"])] = {
                "kc_name": data.get("kc_name"),
                **question,
            }

    return tasks


@st.cache_data(ttl=1)
def load_practices() -> list[dict]:
    return load_python_tasks(TASK_SOURCE_DIR)


@st.cache_data(ttl=1)
def load_preset_profile_ids(profile_path: str) -> list[str]:
    path = Path(profile_path)
    if not path.exists():
        return []

    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted(data.keys())


def collect_all_kcs(tasks: dict) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    for task in tasks.values():
        primary_kcs, _ = _normalize_primary_kcs(task.get("primary_kcs", []))
        for concept in primary_kcs:
            if concept not in seen:
                seen.add(concept)
                ordered.append(concept)

    return ordered


def _agent_state_slug(agent_id: str) -> str:
    slug = "".join(
        ch if ch.isalnum() else "_"
        for ch in str(agent_id).strip().lower()
    ).strip("_")
    return slug or "agent"


def _build_custom_simulation(
    simulation_id: str,
    confidence_tendency: str,
    selection_preference: str,
    considers_learning_needs: bool,
    considers_prerequisites: bool,
    kc_mastery: dict[str, float],
) -> SimulationProfile:
    knowledge: list[KnowledgeProfile] = []

    for index, (concept, score) in enumerate(kc_mastery.items(), start=1):
        attempts = 10
        correct = max(0, min(attempts, int(round(score * attempts))))

        knowledge.append(KnowledgeProfile(
            concept_name=concept,
            concept_id=index,
            attempts=attempts,
            correct=correct,
            proficiency=score,
            history_source="custom_ui",
            proficiency_source="custom_ui",
        ))

    return SimulationProfile(
        simulation_id=simulation_id,
        knowledge=tuple(knowledge),
        confidence=ConfidenceProfile(
            tendency=confidence_tendency,
            description="Configured from UI.",
            source="custom_ui",
        ),
        task_selection=TaskSelectionProfile(
            preference=selection_preference,
            considers_learning_needs=considers_learning_needs,
            considers_prerequisites=considers_prerequisites,
            description="Configured from UI.",
            source="custom_ui",
        ),
    )


def run_simulation_from_ui(
    *,
    agent_specs: list[dict],
    llm_provider: str,
    max_steps: int,
    kc_match_mode: str,
    data_dir: Path,
    result_dir: Path,
) -> dict:
    practices = load_practices()[:max_steps]
    results = []

    for spec in agent_specs:
        agent_kc_scope = spec.get("kc_scope", [])
        result = run_agent(
            simulation_id=spec["simulation_id"],
            base_student_id=spec["base_student_id"],
            simulation=spec["simulation"],
            practices=practices,
            data_dir=data_dir,
            llm_provider=llm_provider,
            kc_scope=agent_kc_scope,
            kc_match_mode=kc_match_mode,
            initial_mastery_overrides=spec.get("initial_mastery_overrides"),
        )
        results.append(result)

    kc_scope_by_agent = {
        spec["simulation_id"]: spec.get("kc_scope", [])
        for spec in agent_specs
    }

    summary = {
        "illustrative_only": True,
        "num_agents": len(results),
        "student_id": (
            agent_specs[0]["base_student_id"]
            if agent_specs
            else None
        ),
        "llm_provider": llm_provider,
        "dadc_proficiency_prompting": True,
        "kc_scope": [],
        "kc_scope_by_agent": kc_scope_by_agent,
        "kc_match_mode": kc_match_mode,
        "generated_from_ui": True,
        "results": results,
    }

    result_dir.mkdir(parents=True, exist_ok=True)
    save_json(result_dir / "agent_timeline.json", results)
    save_json(result_dir / "summary.json", summary)

    return summary


def control_label(control: str | None) -> str:
    labels = {
        "ai_control": "AI Control",
        "shared_control": "Shared Control",
        "learner_led": "Learner-Led",
        "no_allocation": "No Allocation",
    }
    return labels.get(control or "", control or "Unknown")


def state_table(state: dict) -> None:
    st.dataframe(
        [
            {"State": key, "Value": value}
            for key, value in state.items()
        ],
        hide_index=True,
        use_container_width=True,
    )


def _as_text_list(value) -> list[str]:
    """将 KC 或先修项转换为适合展示的字符串列表。"""
    if value is None:
        return []

    if isinstance(value, str):
        return [value] if value.strip() else []

    if not isinstance(value, (list, tuple)):
        return []

    return [
        str(item)
        for item in value
        if item is not None and str(item).strip()
    ]


def question_panel(item: dict, tasks: dict) -> None:
    """展示当前 Agent 实际选中的题目。"""
    exercise_id = item.get("exercise_id")
    task = tasks.get(str(exercise_id))

    st.markdown("#### Selected Question")

    if task:
        st.markdown(
            f"**{task.get('title', 'Untitled question')}** "
            f"(`{task.get('id', exercise_id)}`)"
        )
        st.write(task.get("description", ""))

        if task.get("examples"):
            with st.expander("Examples"):
                for example in task["examples"]:
                    st.code(
                        f"Input: {example.get('input')}\n"
                        f"Output: {example.get('output')}",
                        language="text",
                    )
    else:
        st.caption(
            f"Question details unavailable for exercise `{exercise_id}`."
        )

    # 新回放优先使用日志中的 KC；旧回放回退到题库。
    primary_kcs = item.get("selected_primary_kcs")

    if primary_kcs is None and task:
        primary_kcs = task.get("primary_kcs")

    if primary_kcs is None:
        primary_kcs = item.get("selected_concept")

    related_kcs = item.get("selected_related_kcs")

    if related_kcs is None and task:
        related_kcs = task.get("related_kcs")

    st.write(
        f"Primary KCs: "
        f"`{', '.join(_as_text_list(primary_kcs)) or 'None'}`"
    )
    st.write(
        f"Related KCs: "
        f"`{', '.join(_as_text_list(related_kcs)) or 'None'}`"
    )

    difficulty = item.get("selected_difficulty")

    if difficulty is None and task:
        difficulty = task.get("difficulty")

    foundational = item.get("selected_foundational")

    if foundational is None and task:
        foundational = task.get("foundational")

    st.write(f"Difficulty: `{difficulty}`")
    st.write(f"Foundational: `{foundational}`")


def selection_details_panel(item: dict) -> None:
    """展示多 KC 聚合评分和各 KC 的选题明细。"""
    st.markdown("#### Selection Details")

    details = item.get("selection_score_details")

    if not isinstance(details, dict) or not details:
        st.caption("No selection score details in this replay.")
        return

    summary = {
        "total": details.get("total"),
        "mastery_component": details.get("mastery_component"),
        "preference_component": details.get("preference_component"),
        "mastery_aggregation": details.get("mastery_aggregation"),
        "rank_runtime": details.get("rank_runtime"),
        "allowed_runtime_ranks": details.get("allowed_runtime_ranks"),
    }

    state_table({
        key: value
        for key, value in summary.items()
        if value is not None
    })

    kc_details = details.get("kc_mastery_details")

    if isinstance(kc_details, list) and kc_details:
        st.markdown("**Per-KC mastery alignment**")
        st.dataframe(
            kc_details,
            hide_index=True,
            use_container_width=True,
        )

    weakness_details = details.get("kc_weakness_details")

    if isinstance(weakness_details, list) and weakness_details:
        with st.expander("Per-KC weakness details"):
            st.caption(
                "Weakness may come from simulation knowledge profile or "
                "from mastery fallback when profile entries are missing."
            )
            st.dataframe(
                weakness_details,
                hide_index=True,
                use_container_width=True,
            )

    reason_codes = details.get("reason_codes") or []
    warnings = details.get("warnings") or []

    if reason_codes:
        st.caption(
            "Reason codes: " + ", ".join(map(str, reason_codes))
        )

    if warnings:
        st.warning("\n".join(map(str, warnings)))


def kc_update_panel(item: dict) -> None:
    """展示作答后的多 KC 证据分配和更新。"""
    st.markdown("#### KC Update Details")

    update = item.get("kc_update_details")

    if not isinstance(update, dict):
        st.caption("No multi-KC update details in this replay.")
        return

    st.write(f"Signal method: `{update.get('signal_method', 'unknown')}`")
    st.write(
        "Total effective evidence: "
        f"`{update.get('total_effective_evidence', 0)}`"
    )

    allocations = update.get("evidence_allocations") or {}

    if allocations:
        st.markdown("**Evidence allocations**")
        st.json(allocations)

    updates = update.get("updates")

    if isinstance(updates, list) and updates:
        st.markdown("**Per-KC updates**")
        st.dataframe(
            updates,
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("No KC updates were recorded.")

    reason_codes = update.get("reason_codes") or []

    if reason_codes:
        st.caption(
            "Reason codes: " + ", ".join(map(str, reason_codes))
        )

    st.caption(
        "These are heuristic demo updates; they do not identify "
        "which KC the learner actually used."
    )


def no_allocation_panel(result: dict, record: dict) -> None:
    """展示未分配题目的终止步骤，不虚构作答结果。"""
    st.markdown(f"### {result.get('simulation_id', 'Unknown agent')}")
    st.warning("No Allocation")

    st.write(f"Step: `{record.get('step')}`")
    st.write(f"Reason code: `{record.get('reason_code', 'unknown')}`")
    st.write(f"Reason: {record.get('reason', 'No reason recorded.')}")

    candidate_ids = record.get("candidate_ids") or []
    st.write(
        "Policy candidate IDs: "
        f"`{', '.join(map(str, candidate_ids)) or 'None'}`"
    )

    st.markdown("#### Policy State Before Termination")
    state_table(record.get("policy_state") or {})

    details = record.get("selection_score_details")

    if isinstance(details, dict) and details:
        with st.expander("Boundary / selection diagnostics"):
            st.json(details)



def agent_panel(result: dict, item: dict, tasks: dict) -> None:
    color = "red" if item["outcome"] == 0 else "green"

    st.markdown(f"### {result['simulation_id']}")
    st.caption(
        f"Confidence tendency: **{result['confidence_tendency']}**  |  "
        f"Selection tendency: **{result['task_selection_preference']}**"
    )

    st.markdown("#### Profile")
    st.write(f"- Base student: `{result.get('base_student_id', 'unknown')}`")
    st.write(f"- Agent: `{result['simulation_id']}`")
    st.write(f"- Success rate: `{result['success_rate']:.1%}`")

    # 每个 Agent 分别展示自己选中的题目。
    question_panel(item, tasks)

    st.markdown("#### Policy State Before Answer")
    state_table(item["policy_state"])

    selection_details_panel(item)

    st.markdown("#### Agent Outputs")
    st.write(f"**Task 1 - Attempt:** {item['agent_task1']}")
    st.write(f"**Task 2 - Concept:** {item['agent_task2']}")
    st.write(f"**Task 4 - Confidence Prediction:** {item['agent_task4']}")

    st.markdown("#### Round Result")
    st.markdown(f":{color}[Demo outcome: {item['outcome']}]")
    st.write(
        "Reported confidence: "
        f"`{item['reported_confidence'] if item['reported_confidence'] is not None else 'not asked'}`"
    )

    if item.get("estimated_success_prob") is not None:
        st.write(
            "Estimated demo success probability: "
            f"`{item['estimated_success_prob']}`"
        )

    st.markdown("#### Control Allocation")
    st.info(control_label(item["control"]))
    st.write(f"Support: `{item['support'] or 'None'}`")

    st.markdown("#### Updated State")
    state_table(item["updated_state"])

    kc_update_panel(item)



def render_timeline(results: list[dict]) -> None:
    st.markdown("## Control Allocation Timeline")

    rows = []

    for result in results:
        for item in result.get("history", []):
            rows.append({
                "Step": item["step"],
                "Agent": result["simulation_id"],
                "Control": control_label(item["control"]),
                "Outcome": item["outcome"],
                "Selected": item["selected_id"],
                "Reason code": None,
            })

        # no_allocation 没有作答结果，单独显示。
        stopped = result.get("no_allocation")

        if isinstance(stopped, dict):
            rows.append({
                "Step": stopped.get("step"),
                "Agent": result["simulation_id"],
                "Control": control_label(stopped.get("control")),
                "Outcome": None,
                "Selected": None,
                "Reason code": stopped.get("reason_code"),
            })

    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.caption("No answered or no-allocation steps in this replay.")


def main() -> None:
    st.set_page_config(
        page_title="Dynamic Control Allocation Pilot",
        layout="wide",
    )
    apply_global_zoom_out()

    st.title("Dynamic Control Allocation - Two-Agent Pilot")
    st.caption(
        "Illustrative simulation only. Demo outcomes are not "
        "empirical evidence of learning effectiveness."
    )

    tasks = load_tasks()
    all_kcs = collect_all_kcs(tasks)

    if "has_run_current_session" not in st.session_state:
        st.session_state["has_run_current_session"] = False

    st.sidebar.header("Simulation Setup")
    default_presets = ["student_A_DADC", "student_B_DADC"]

    if st.sidebar.button("Reset student agents"):
        reset_keys = [
            key
            for key in list(st.session_state.keys())
            if key.startswith("agentcfg_")
        ]
        for key in reset_keys:
            del st.session_state[key]

        st.session_state["selected_presets"] = [
            item for item in default_presets
            if item in load_preset_profile_ids(str(PRESET_PROFILE_PATH))
        ]
        st.session_state["enable_custom_agent"] = False
        st.session_state["custom_simulation_id"] = "student_1"
        st.session_state["custom_confidence_tendency"] = "unknown"
        st.session_state["custom_selection_preference"] = "default"
        st.session_state["custom_considers_learning_needs"] = True
        st.session_state["custom_considers_prerequisites"] = True
        st.session_state["has_run_current_session"] = False
        st.sidebar.success("Student agent settings reset to defaults.")
        st.rerun()

    preset_profile_path = st.sidebar.text_input(
        "Preset profile file",
        value=str(PRESET_PROFILE_PATH),
        help="Use a _DADC profile file. Existing file is kept unchanged.",
        key="preset_profile_path",
    )

    preset_ids = load_preset_profile_ids(preset_profile_path)
    selectable_presets = [
        item for item in preset_ids
        if item.startswith("student_")
        and any(item.endswith(f"{letter}_DADC") for letter in ["A", "B", "C", "D", "E"])
    ]

    selected_presets = st.sidebar.multiselect(
        "Preset agents (A-E, up to 2)",
        options=selectable_presets,
        default=[item for item in default_presets if item in selectable_presets],
        key="selected_presets",
    )

    enable_custom_agent = st.sidebar.checkbox(
        "Add one custom agent",
        value=False,
        key="enable_custom_agent",
    )

    custom_simulation_id = st.sidebar.text_input(
        "Custom agent id",
        value="student_1",
        disabled=not enable_custom_agent,
        key="custom_simulation_id",
    )
    st.sidebar.caption(f"Custom base student id is fixed to {CUSTOM_BASE_STUDENT_ID}.")
    custom_confidence_tendency = st.sidebar.selectbox(
        "Custom confidence tendency",
        options=["unknown", "overestimate", "underestimate", "roughly_aligned"],
        index=0,
        disabled=not enable_custom_agent,
        key="custom_confidence_tendency",
    )
    custom_selection_preference = st.sidebar.selectbox(
        "Custom task selection preference",
        options=["default", "prefer_challenge", "practice_weak_topics"],
        index=0,
        disabled=not enable_custom_agent,
        key="custom_selection_preference",
    )
    custom_considers_learning_needs = st.sidebar.checkbox(
        "Custom: considers learning needs",
        value=True,
        disabled=not enable_custom_agent,
        key="custom_considers_learning_needs",
    )
    custom_considers_prerequisites = st.sidebar.checkbox(
        "Custom: considers prerequisites",
        value=True,
        disabled=not enable_custom_agent,
        key="custom_considers_prerequisites",
    )

    agent_targets: list[dict] = []
    for simulation_id in selected_presets:
        agent_targets.append({
            "simulation_id": simulation_id,
            "base_student_id": None,
            "kind": "preset",
        })

    if enable_custom_agent:
        agent_targets.append({
            "simulation_id": custom_simulation_id.strip() or "student_1",
            "base_student_id": CUSTOM_BASE_STUDENT_ID,
            "kind": "custom",
        })

    st.markdown('<div class="group-panel config-panel">', unsafe_allow_html=True)
    st.markdown("## Agent-specific KC Configuration")
    st.caption(
        "Each agent has independent KC selection and initial proficiency settings. "
        "Click Apply in each tab to set active KC sliders for that agent."
    )

    agent_config_map: dict[str, dict] = {}

    if not agent_targets:
        st.info("Select at least one preset agent or add one custom agent to configure KC settings.")
    else:
        tabs = st.tabs([item["simulation_id"] for item in agent_targets])

        for tab, target in zip(tabs, agent_targets):
            simulation_id = target["simulation_id"]
            slug = _agent_state_slug(simulation_id)
            selected_key = f"agentcfg_{slug}_selected_kcs"
            applied_key = f"agentcfg_{slug}_applied_kcs"
            override_key = f"agentcfg_{slug}_override"

            if selected_key not in st.session_state:
                st.session_state[selected_key] = list(all_kcs)

            if applied_key not in st.session_state:
                st.session_state[applied_key] = list(all_kcs)

            if override_key not in st.session_state:
                st.session_state[override_key] = False

            with tab:
                st.write(
                    f"Agent: `{simulation_id}` | "
                    f"Type: `{target['kind']}`"
                )

                st.multiselect(
                    "Practice KCs",
                    options=all_kcs,
                    key=selected_key,
                )

                apply_col, reset_col = st.columns(2)

                if apply_col.button("Apply KC selection", key=f"agentcfg_{slug}_apply"):
                    normalized_scope, _ = _normalize_primary_kcs(
                        st.session_state.get(selected_key, [])
                    )
                    if normalized_scope:
                        st.session_state[applied_key] = normalized_scope
                        st.session_state[override_key] = True
                        st.success(
                            f"Applied {len(normalized_scope)} KC(s) for this agent."
                        )
                    else:
                        st.warning(
                            "No valid KC selected. Keeping previously applied KC set."
                        )

                if reset_col.button("Reset KC selection", key=f"agentcfg_{slug}_reset"):
                    previously_applied = st.session_state.get(applied_key, [])
                    for kc in previously_applied:
                        mastery_key = f"agentcfg_{slug}_mastery_{kc}"
                        if mastery_key in st.session_state:
                            del st.session_state[mastery_key]

                    st.session_state[applied_key] = []
                    st.session_state[override_key] = False
                    st.info("KC selection reset for this agent. Re-select and click Apply.")

                applied_kc_scope = st.session_state.get(applied_key, [])
                st.caption(
                    "Applied KC(s): "
                    f"{', '.join(applied_kc_scope) if applied_kc_scope else 'none'}"
                )

                override_initial_mastery = st.checkbox(
                    "Override initial KC proficiency",
                    key=override_key,
                )

                initial_mastery_override: dict[str, float] = {}

                if not applied_kc_scope:
                    st.info("No KC applied. Select KC(s) and click Apply KC selection.")
                else:
                    if not override_initial_mastery:
                        st.caption("Enable override above to activate these sliders.")

                    for kc in applied_kc_scope:
                        mastery_key = f"agentcfg_{slug}_mastery_{kc}"
                        initial_mastery_override[kc] = st.slider(
                            f"{kc}",
                            min_value=0.0,
                            max_value=1.0,
                            value=0.5,
                            step=0.01,
                            key=mastery_key,
                            disabled=not override_initial_mastery,
                        )

                normalized_selected_scope, _ = _normalize_primary_kcs(
                    st.session_state.get(selected_key, [])
                )
                effective_scope = (
                    list(applied_kc_scope)
                    if applied_kc_scope
                    else normalized_selected_scope
                )

                if not effective_scope:
                    effective_scope = list(all_kcs)

                agent_config_map[simulation_id] = {
                    "kc_scope": effective_scope,
                    "initial_mastery_overrides": (
                        initial_mastery_override
                        if override_initial_mastery
                        else None
                    ),
                }

    st.markdown("</div>", unsafe_allow_html=True)

    kc_match_mode = st.sidebar.radio(
        "Multi-KC match rule",
        options=["any", "all"],
        index=0,
        help="any: at least one primary KC matches; all: all primary KCs must be selected.",
    )

    st.sidebar.markdown("### Run")
    llm_provider = st.sidebar.selectbox(
        "LLM provider",
        options=["openai", "mock"],
        index=0,
    )
    st.sidebar.caption("Choose provider here, then click Run / Simulate.")
    max_steps_run = st.sidebar.slider("Max steps", 1, 50, 21)
    run_clicked = st.sidebar.button("Run / Simulate", type="primary")

    if run_clicked:
        if len(selected_presets) > 2:
            st.sidebar.error("At most 2 preset agents can be selected.")
            st.stop()

        agent_specs: list[dict] = []

        for simulation_id in selected_presets:
            base_student_id, simulation = load_simulation_profile(
                preset_profile_path,
                simulation_id,
            )
            config = agent_config_map.get(simulation_id, {})
            agent_specs.append({
                "simulation_id": simulation_id,
                "base_student_id": base_student_id,
                "simulation": simulation,
                "kc_scope": config.get("kc_scope", list(all_kcs)),
                "initial_mastery_overrides": config.get("initial_mastery_overrides"),
            })

        if enable_custom_agent:
            custom_agent_id = custom_simulation_id.strip() or "student_1"
            custom_config = agent_config_map.get(custom_agent_id, {})
            normalized_custom_scope = custom_config.get("kc_scope", list(all_kcs))
            custom_override = custom_config.get("initial_mastery_overrides")
            custom_mastery = {
                kc: (custom_override or {}).get(kc, 0.5)
                for kc in normalized_custom_scope
            }
            custom_simulation = _build_custom_simulation(
                simulation_id=custom_agent_id,
                confidence_tendency=custom_confidence_tendency,
                selection_preference=custom_selection_preference,
                considers_learning_needs=custom_considers_learning_needs,
                considers_prerequisites=custom_considers_prerequisites,
                kc_mastery=custom_mastery,
            )
            agent_specs.append({
                "simulation_id": custom_simulation.simulation_id,
                "base_student_id": CUSTOM_BASE_STUDENT_ID,
                "simulation": custom_simulation,
                "kc_scope": normalized_custom_scope,
                "initial_mastery_overrides": custom_override,
            })

        if not agent_specs:
            st.sidebar.error("Select at least one preset agent or add one custom agent.")
            st.stop()

        if len(agent_specs) > 3:
            st.sidebar.error("At most 3 agents are allowed in one run.")
            st.stop()

        with st.spinner("Running student agent simulation..."):
            summary = run_simulation_from_ui(
                agent_specs=agent_specs,
                llm_provider=llm_provider,
                max_steps=max_steps_run,
                kc_match_mode=kc_match_mode,
                data_dir=PROJECT_ROOT / "data" / "demo_DADC",
                result_dir=DEFAULT_RESULT_DIR,
            )

        load_summary.clear()
        st.session_state["has_run_current_session"] = True
        st.sidebar.success(
            f"Simulation completed: {summary.get('num_agents', 0)} agents."
        )

    st.sidebar.header("Data Source")
    summary_name = st.sidebar.selectbox(
        "Replay dataset",
        ["pilot_demo_DADC", "pilot_demo"],
        index=0,
        help="Choose which replay summary to visualize.",
    )

    st.markdown('<div class="group-panel results-panel">', unsafe_allow_html=True)
    st.markdown("## Simulation Results")

    if not st.session_state.get("has_run_current_session", False):
        st.info("No simulation results yet. Configure agents and click Run / Simulate.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    summary = load_summary(summary_name)

    if not summary:
        st.info("No simulation results yet. Configure agents and click Run / Simulate.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    results = summary.get("results", [])

    if not results:
        st.info("No simulation results yet. Configure agents and click Run / Simulate.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    replay_steps = []

    for result in results:
        for item in result.get("history", []):
            item_step = item.get("step")

            if isinstance(item_step, int) and item_step >= 1:
                replay_steps.append(item_step)

        stopped = result.get("no_allocation")

        if isinstance(stopped, dict):
            stopped_step = stopped.get("step")

            if isinstance(stopped_step, int) and stopped_step >= 1:
                replay_steps.append(stopped_step)

    # num_steps 只统计已作答题目，因此还要把 no_allocation
    # 的终止步骤纳入滑块范围。
    max_steps = max(replay_steps, default=0)

    st.sidebar.header("Replay Controls")
    if max_steps <= 1:
        step = 1
        st.sidebar.write("Step: 1")
    else:
        step = st.sidebar.slider("Step", 1, max_steps, 1)

    st.sidebar.caption(
        f"Replay: {summary_name} | "
        f"Illustrative Python source: {len(tasks)} tasks"
    )

    current_items = []

    for result in results:
        item = next(
            (
                entry
                for entry in result.get("history", [])
                if entry.get("step") == step
            ),
            None,
        )

        stopped = result.get("no_allocation")

        if not isinstance(stopped, dict) or stopped.get("step") != step:
            stopped = None

        current_items.append((result, item, stopped))

    if max_steps == 0:
        st.info("This replay contains no answered or no-allocation steps.")

    st.markdown("## Agents")
    columns = st.columns(len(current_items))

    for column, (result, item, stopped) in zip(columns, current_items):
        with column:
            if item is not None:
                agent_panel(result, item, tasks)
            elif stopped is not None:
                no_allocation_panel(result, stopped)
            else:
                st.markdown(f"### {result['simulation_id']}")
                st.warning("This agent has no record for this step.")

    render_timeline(results)
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
