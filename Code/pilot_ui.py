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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = PROJECT_ROOT / "Code" / "pilot_demo" / "summary.json"
TASK_SOURCE_DIR = PROJECT_ROOT / "datasource"


@st.cache_data(ttl=1)
def load_summary() -> dict:
    if not SUMMARY_PATH.exists():
        return {}
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=1)
def load_tasks() -> dict:
    tasks = {}
    for path in sorted(TASK_SOURCE_DIR.glob("python_*_tasks.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for question in data["questions"]:
            tasks[question["id"]] = {
                "kc_name": data["kc_name"],
                **question,
            }
    return tasks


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


def agent_panel(result: dict, item: dict) -> None:
    color = "red" if item["outcome"] == 0 else "green"

    st.markdown(f"### {result['simulation_id']}")
    st.caption(
        f"Confidence tendency: **{result['confidence_tendency']}**  |  "
        f"Selection tendency: **{result['task_selection_preference']}**"
    )

    st.markdown("#### Profile")
    st.write("- Base student: `5`")
    st.write(f"- Agent: `{result['simulation_id']}`")
    st.write(f"- Success rate: `{result['success_rate']:.1%}`")

    st.markdown("#### Policy State Before Answer")
    state_table(item["policy_state"])

    st.markdown("#### Agent Outputs")
    st.write(f"**Task 1 - Attempt:** {item['agent_task1']}")
    st.write(f"**Task 2 - Concept:** {item['agent_task2']}")
    st.write(f"**Task 4 - Confidence Prediction:** {item['agent_task4']}")

    st.markdown("#### Round Result")
    st.markdown(f":{color}[Actual outcome: {item['outcome']}]")
    st.write(
        "Reported confidence: "
        f"`{item['reported_confidence'] if item['reported_confidence'] is not None else 'not asked'}`"
    )

    st.markdown("#### Control Allocation")
    st.info(control_label(item["control"]))
    st.write(f"Support: `{item['support'] or 'None'}`")

    st.markdown("#### Updated State")
    state_table(item["updated_state"])


def render_timeline(results: list[dict]) -> None:
    st.markdown("## Control Allocation Timeline")

    rows = []
    for result in results:
        for item in result["history"]:
            rows.append({
                "Step": item["step"],
                "Agent": result["simulation_id"],
                "Control": control_label(item["control"]),
                "Outcome": item["outcome"],
                "Selected": item["selected_id"],
            })

    st.dataframe(rows, hide_index=True, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="Dynamic Control Allocation Pilot",
        layout="wide",
    )

    st.title("Dynamic Control Allocation - Two-Agent Pilot")
    st.caption(
        "Illustrative simulation only. The Mock LLM and demo outcomes are not "
        "empirical evidence of learning effectiveness."
    )

    summary = load_summary()
    tasks = load_tasks()

    if not summary:
        st.error("No pilot summary found. Run pilot_demo.py first.")
        return

    results = summary["results"]
    max_steps = max(result["num_steps"] for result in results)

    st.sidebar.header("Replay Controls")
    if max_steps <= 1:
        step = 1
        st.sidebar.write("Step: 1")
    else:
        step = st.sidebar.slider("Step", 1, max_steps, 1)
    st.sidebar.caption(
        f"Illustrative Python source: {len(tasks)} tasks | "
        f"LLM provider: {summary.get('llm_provider', 'unknown')}"
    )

    current_items = []
    for result in results:
        item = next(
            (entry for entry in result["history"] if entry["step"] == step),
            None,
        )
        current_items.append((result, item))

    st.markdown("## Current Question")
    first_item = current_items[0][1]

    if first_item:
        task = tasks.get(first_item["exercise_id"])
        if task:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.markdown(f"### {task['title']} (`{task['id']}`)")
                st.write(task["description"])

                if task.get("examples"):
                    st.markdown("**Examples**")
                    for example in task["examples"]:
                        st.code(
                            f"Input: {example['input']}\nOutput: {example['output']}",
                            language="text",
                        )

            with col_b:
                st.markdown("**Task Metadata**")
                st.write(f"KC: `{', '.join(task['primary_kcs'])}`")
                st.write(f"Difficulty: `{task['difficulty']}`")
                st.write(f"Foundational: `{task['foundational']}`")
                prerequisite_ids = task.get("prerequisite_ids", [])
                st.write(f"Prerequisites: `{', '.join(prerequisite_ids) or 'None'}`")

    st.markdown("## Agents")
    columns = st.columns(len(current_items))

    for column, (result, item) in zip(columns, current_items):
        with column:
            if item:
                agent_panel(result, item)
            else:
                st.warning("This agent has no record for this step.")

    render_timeline(results)


if __name__ == "__main__":
    main()
