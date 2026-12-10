import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = Path(os.getenv("AGENT4EDU_DATA_PATH", PROJECT_ROOT / "data" / "demo"))
RESULT_PATH = Path(os.getenv("AGENT4EDU_RESULT_PATH", BASE_DIR / "simulation"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", os.getenv("AGENT4EDU_POE_API_KEY", ""))
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.poe.com/v1")

SIM_PARAMS = {
    "memory_source": os.getenv("AGENT4EDU_MEMORY_SOURCE", "real"),
    "learning_effect": os.getenv("AGENT4EDU_LEARNING_EFFECT", "yes"),
    "forgetting_effect": os.getenv("AGENT4EDU_FORGETTING_EFFECT", "yes"),
    "reflection_choice": os.getenv("AGENT4EDU_REFLECTION", "yes"),
    "sim_strategy": os.getenv("AGENT4EDU_SIM_STRATEGY", "performance"),
    "gpt_type": int(os.getenv("AGENT4EDU_GPT_TYPE", "0")),
    "short_term_size": int(os.getenv("AGENT4EDU_SHORT_TERM_SIZE", "5")),
    "long_term_thresh": int(os.getenv("AGENT4EDU_LONG_TERM_THRESH", "5")),
    "forget_lambda": float(os.getenv("AGENT4EDU_FORGET_LAMBDA", "0.99")),
    "llm_provider": os.getenv("AGENT4EDU_LLM_PROVIDER", "openai"),
}

# 扩展画像的模拟学生设定。
# 这些行为特征是实验假设，不是从 student 5 的真实日志推断出来的。
SIMULATION_PROFILES = [
    {
        "simulation_id": "student_5_A",
        "base_student_id": 5,
        "confidence": {
            "tendency": "overestimate",
            "description": "Tends to report higher confidence than warranted.",
        },
        "task_selection": {
            "preference": "prefer_challenge",
            "considers_learning_needs": False,
            "considers_prerequisites": False,
            "description": (
                "Often chooses challenging tasks without checking prerequisites."
            ),
        },
    },
    {
        "simulation_id": "student_5_B",
        "base_student_id": 5,
        "confidence": {
            "tendency": "underestimate",
            "description": "Tends to report lower confidence than warranted.",
        },
        "task_selection": {
            "preference": "practice_weak_topics",
            "considers_learning_needs": True,
            "considers_prerequisites": True,
            "description": (
                "Tends to select tasks based on learning needs and prerequisites."
            ),
        },
    },
]
