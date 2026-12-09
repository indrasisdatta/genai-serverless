"""CRAG core graph (Weeks 1–3; renamed from graph.py in Week 6)."""

from langgraph.graph import StateGraph, START, END

from agentic_rag.qa.state import QAState
from agentic_rag.qa import nodes
from agentic_rag.qa.edges import after_grade, after_check


def build_qa_core(retriever, checkpointer=None):
    """Build and compile the CRAG core graph."""
    g = StateGraph(QAState)

    g.add_node("retrieve", nodes.make_retrieve(retriever))
    g.add_node("grade", nodes.grade)
    g.add_node("rewrite", nodes.rewrite)
    g.add_node("generate", nodes.generate)
    g.add_node("check", nodes.check)
    g.add_node("finalize", nodes.finalize)
    g.add_node("abstain", nodes.abstain)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        after_grade,
        {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"},
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "check")
    g.add_conditional_edges(
        "check",
        after_check,
        {"finalize": "finalize", "generate": "generate", "abstain": "abstain"},
    )
    g.add_edge("finalize", END)
    g.add_edge("abstain", END)

    return g.compile(checkpointer=checkpointer)