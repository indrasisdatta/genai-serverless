"""Comparison wrapper: route → fan-out → merge (Week 6)."""

import re
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from agentic_rag.config import settings
from agentic_rag.llm import get_answer_llm
from agentic_rag.prompts import load_prompt
from agentic_rag.qa.state import PolicyQAState, Source
from agentic_rag.qa.core_graph import build_qa_core


COMPARE_HINTS = re.compile(r"\b(vs\.?|versus|compare|comparison|difference|differ)\b", re.I)


def find_targets(question: str, known_product_lines: set[str]) -> list[str]:
    """Plan names from the documents table that appear in the question."""
    found = [pl for pl in sorted(known_product_lines)
             if re.search(rf"\b{re.escape(pl)}\b", question, re.I)]
    return found[: settings.max_compare_targets]


def make_route(known_product_lines: set[str]):
    def route(state: PolicyQAState) -> dict:
        q = state["question"]
        targets = find_targets(q, known_product_lines) if COMPARE_HINTS.search(q) else []
        return {"kind": "comparison" if len(targets) >= 2 else "simple", "targets": targets}
    return route


def dispatch(state: PolicyQAState):
    """Conditional edge: a node name for simple, a list of Sends for comparisons."""
    if state["kind"] == "simple":
        return "simple"
    return [Send("sub_qa", {"question": state["question"], "product_line": t}) for t in state["targets"]]


def merge(state: PolicyQAState) -> dict:
    """Merge parallel findings into a cited comparison table."""
    findings = state["findings"]
    pooled = list({s["ref"]: s for f in findings for s in f["sources"]}.values())
    text = "\n\n".join(f"### {f['target']} ({f['status']})\n{f['answer']}" for f in findings)
    msg = get_answer_llm(tag="qa_answer").invoke(
        load_prompt("qa_merge").format(question=state["question"], findings=text))
    answered = sum(f["status"] == "answered" for f in findings)
    status = ("answered" if answered == len(findings)
              else "partial" if answered else "abstained")
    return {"answer": msg.content, "sources": pooled, "status": status}


def build_policy_qa(retriever, known_product_lines: set[str]):
    """Build the Policy QA graph: route → simple | sub_qa × N → merge."""
    core = build_qa_core(retriever)

    async def simple(state: PolicyQAState, config: RunnableConfig) -> dict:
        out = await core.ainvoke({"question": state["question"]}, config)
        return {"answer": out["answer"], "sources": out.get("sources", []), "status": out["status"]}

    async def sub_qa(inp: dict, config: RunnableConfig) -> dict:
        # inp is the Send payload, not the full state
        target = inp["product_line"]
        out = await core.ainvoke({
            "question": f"For the {target} plan: {inp['question']}",
            "product_line": target,
        }, config)
        return {"findings": [{
            "target": target,
            "answer": out["answer"],
            "status": out["status"],
            "sources": out.get("sources", [])
        }]}

    g = StateGraph(PolicyQAState)

    g.add_node("route", make_route(known_product_lines))
    g.add_node("simple", simple)
    g.add_node("sub_qa", sub_qa)
    g.add_node("merge", merge)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", dispatch, ["simple", "sub_qa"])
    g.add_edge("sub_qa", "merge")  # waits for all parallel branches
    g.add_edge("simple", END)
    g.add_edge("merge", END)

    return g.compile()
