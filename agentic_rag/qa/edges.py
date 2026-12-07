"""Edge functions for the Policy QA subgraph.

START → retrieve → grade ──relevant──▶ generate → check ──grounded──▶ finalize → END
                     │                 ▲          │
                     │ none relevant   │          │ not grounded (1 retry)
                     ▼                 └──────────┘
                   rewrite → retrieve         │ still not grounded
                     │ retries exhausted       ▼
                     └────────────────▶ abstain → END
"""

from agentic_rag.qa.nodes import ABSTAIN_MSG
from agentic_rag.config import settings


def after_grade(state) -> str:
    if state.get("sources"):
        return "generate"
    if state.get("retries", 0) < settings.max_qa_retries:
        return "rewrite"
    return "abstain"


def after_check(state) -> str:
    if ABSTAIN_MSG in state.get("answer", ""):
        return "abstain"
    if state.get("grounded"):
        return "finalize"
    if state.get("gen_attempts", 0) < settings.max_gen_attempts:
        return "generate"
    return "abstain"