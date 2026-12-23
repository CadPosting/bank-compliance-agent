"""Graph state (TDD 1.3, M2 Part A).

``AgentState`` is exactly the TDD 1.3 TypedDict, plus ``RetrievedChunk``.
``new_turn_input`` applies the per-turn reset: only ``messages`` and
``language`` carry over between turns.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages


class RetrievedChunk(TypedDict):
    """One retrieved chunk, as the ``retrieve`` node returns it (TDD 6)."""

    chunk_id: str
    doc_id: str
    page: int | None
    heading: str | None
    text: str
    score: float
    source_url: NotRequired[str]


class AgentState(TypedDict):
    """The graph state (TDD 1.3). Messages hold masked text only."""

    messages: Annotated[list[AnyMessage], add_messages]
    language: Literal["tr", "en"]
    guard_label: Literal["ok", "injection", "pii_only", "out_of_scope"] | None
    route: Literal["rag", "tool", "draft_email", "out_of_scope"] | None
    query: str
    chunks: list[RetrievedChunk]
    answer: str | None
    answer_numbered: str | None
    citations: list[str]
    citation_occurrences: list[str]
    grade: Literal["supported", "unsupported"] | None
    retries: int
    draft: str | None
    approval: Literal["approved", "edited", "rejected"] | None
    #: The ``answer`` node set this when the model replied with the fixed
    #: NOT_FOUND token (EP-M4-4): the after-answer edge routes the turn to
    #: ``refuse`` with the ``not_found`` reason instead of grading.
    not_found: bool


def new_turn_input(message: str, language: Literal["tr", "en"]) -> dict[str, Any]:
    """Start a new turn: the masked message plus the full per-turn reset.

    The CLI and the API pass the already-masked text here; ``messages`` is
    the only field that carries a new value, everything else is reset (TDD
    1.3). The checkpointer's ``add_messages`` appends the new message to the
    carried-over history.
    """
    return {
        "messages": [HumanMessage(content=message)],
        "language": language,
        "guard_label": None,
        "route": None,
        "query": "",
        "chunks": [],
        "answer": None,
        "answer_numbered": None,
        "citations": [],
        "citation_occurrences": [],
        "grade": None,
        "retries": 0,
        "draft": None,
        "approval": None,
        "not_found": False,
    }
