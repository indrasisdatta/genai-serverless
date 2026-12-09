"""State for the Policy QA subgraph (Weeks 1–6)."""

from typing import TypedDict, Literal, Annotated
import operator


class Source(TypedDict):
    ref: str
    parent_id: str
    doc_id: str | None
    slug: str | None
    title: str | None
    section: str | None
    content: str


class ChildHit(TypedDict):
    id: str
    parent_id: str
    content: str


class QAState(TypedDict, total=False):
    # input
    question: str
    product_line: str | None
    # working
    query: str
    candidates: list[Source]  # everything retrieved
    sources: list[Source]  # after grading
    retries: int
    gen_attempts: int
    feedback: str | None
    grounded: bool
    # output
    answer: str
    status: Literal["answered", "abstained"]


class PolicyQAState(TypedDict, total=False):
    """Outer Policy QA graph: routing + comparisons."""
    question: str
    kind: Literal["simple", "comparison"]
    targets: list[str]
    findings: Annotated[list[dict], operator.add]
    answer: str
    sources: list[Source]
    status: Literal["answered", "abstained", "partial"]