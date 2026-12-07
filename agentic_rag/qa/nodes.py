"""Nodes for the Policy QA subgraph 

retrieve → grade → generate → check → finalize
↑         │     │        │
└ rewrite ┤     └────────┤ not grounded (retry once)
            └ retries used ─▶ abstain


Citation existence	Does the answer contain citations?
Citation validity	Do the cited references exist in retrieved sources?
LLM groundedness	Are the actual claims supported by those sources?

"""

import re
from typing import List

from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate

from agentic_rag.llm import get_answer_llm, structured
from agentic_rag.prompts import load_prompt
from agentic_rag.qa.state import QAState
from agentic_rag.retrieval.retriever import format_sources, unique_parents
from agentic_rag.retrieval.fusion import rrf
from agentic_rag.retrieval.rerank import rerank

# Regex to extract citations from generated answers
REF_RE = re.compile(r"\[ref:([0-9a-f]{8})\]")
ABSTAIN_MSG = "I couldn't find this in the policy documents."


class Relevance(BaseModel):
    relevant_indices: list[int] = Field(default_factory=list)


class Rewrite(BaseModel):
    query: str


class Groundedness(BaseModel):
    grounded: bool
    unsupported_claims: List[str] = Field(default_factory=list)


def make_retrieve(retriever, use_hybrid: bool = True, use_rerank: bool = True):
    """Build the retrieve node with hybrid + rerank"""
    def retrieve(state: QAState) -> dict:
        q, pl = state.get("query") or state["question"], state.get("product_line")
        hits = retriever.vector_children(q, k=20, product_line=pl)
        if use_hybrid:
            hits = rrf([hits, retriever.keyword_children(q, k=20, product_line=pl)])[:20]
        if use_rerank:
            hits = rerank(q, hits, top_n=8)
        parents = retriever.fetch_parents(unique_parents(hits, limit=4))
        return {"query": q, "candidates": parents}
    return retrieve


def grade(state: QAState) -> dict:
    """Batched grader: one LLM call grades all chunks (free-tier tactic)."""
    cands = state.get("candidates", [])
    if not cands:
        return {"sources": []}
    # [0] Refunds are allowed within 30 days.
    # [1] Late payment fees are applicable.
    # [2] Customers can request refunds online.
    passages = "\n\n".join(f"[{i}] {c['content']}" for i, c in enumerate(cands))
    out = structured(Relevance).invoke(
        load_prompt("qa_grade").format(question=state["question"], passages=passages))
    keep = {i for i in out.relevant_indices if 0 <= i < len(cands)}  # never trust indices blindly
    # candidates = all retrieved documents.
    # sources = documents that passed grading
    return {"sources": [c for i, c in enumerate(cands) if i in keep]}


def rewrite(state: QAState) -> dict:
    """Rewrite the query after failed retrieval and increment retries."""
    out = structured(Rewrite).invoke(
        load_prompt("qa_rewrite").format(
            question=state["question"], query=state.get("query") or state["question"]))
    return {"query": out.query, "retries": state.get("retries", 0) + 1}


_gen_prompt = ChatPromptTemplate.from_messages([
    ("system", load_prompt("qa_generate")),
    ("human", "Question:\n{question}\n\nSources:\n{sources}\n\n{feedback}"),
])


def generate(state: QAState) -> dict:
    """Generate an answer from graded chunks (strong model with fallback)."""
    fb = state.get("feedback")
    msg = (_gen_prompt | get_answer_llm(tag="qa_answer")).invoke({
        "question": state["question"],
        "sources": format_sources(state["sources"]),
        "feedback": f"Your previous answer had problems: {fb}. Fix them." if fb else "",
    })
    return {"answer": msg.content, "gen_attempts": state.get("gen_attempts", 0) + 1}


def check(state: QAState) -> dict:
    """Check that the answer is grounded in the retrieved chunks."""
    answer, refs = state["answer"], {s["ref"] for s in state["sources"]}
    cited = set(REF_RE.findall(answer))

    # 1. Deterministic checks: free, catch the most common failures
    if not cited:
        return {"grounded": False, "feedback": "No citations. Cite a [ref:...] after each fact."}
    if not cited <= refs:
        return {"grounded": False, "feedback": f"Invented refs: {sorted(cited - refs)}"}

    # 2. LLM check: are the cited claims actually supported?
    v = structured(Groundedness).invoke(load_prompt("qa_groundedness").format(
        answer=answer, sources=format_sources(state["sources"])))
    return {"grounded": v.grounded,
            "feedback": "; ".join(v.unsupported_claims) if not v.grounded else None}


def finalize(state: QAState) -> dict:
    """Filter sources to only those cited in the answer."""
    cited = set(REF_RE.findall(state["answer"]))
    return {"sources": [s for s in state["sources"] if s["ref"] in cited],
            "status": "answered"}


def abstain(state: QAState) -> dict:
    """Return the standard abstention message."""
    closest = state.get("candidates", [])[:2]
    return {"answer": ABSTAIN_MSG, "sources": closest, "status": "abstained"}