"""The ``grade`` node (TDD 6, M2 Part B).

Checks the answer is supported by the cited chunks with a fast
structured-output call. Two deterministic shortcuts come before the model:

- an unknown ``[n]`` marker reaches the node as a citation ``"[n]"`` that is
  not a chunk id: the grade is ``unsupported`` without a model call (TDD 6);
- a parse error fails closed to ``unsupported``: an ungraded answer must not
  pass (M2 spec: guard and router fail closed; the grade is conservative).
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig
from pydantic import BaseModel

from app.graph.deps import Deps
from app.graph.nodes._util import last_user_text, request_id_from
from app.graph.prompts import GRADE_SYSTEM, grade_user
from app.graph.state import AgentState, RetrievedChunk
from app.logging import get_logger

_logger = get_logger("graph")

Grade = Literal["supported", "unsupported"]


class GradeOutput(BaseModel):
    """Structured output of the grade call (TDD 6)."""

    grade: Grade


def _cited_chunks(state: AgentState) -> list[RetrievedChunk]:
    """The chunks whose ids appear in ``citations``, in citation order."""
    by_id = {str(chunk["chunk_id"]): chunk for chunk in state.get("chunks") or []}
    return [by_id[citation] for citation in state.get("citations") or [] if citation in by_id]


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    chunk_ids = {str(chunk["chunk_id"]) for chunk in state.get("chunks") or []}
    unknown = [c for c in state.get("citations") or [] if c not in chunk_ids]
    if unknown:
        # An [n] that matched no chunk: unsupported without spending a call.
        grade: Grade = "unsupported"
    else:
        # A draft is graded against all retrieved chunks (it cites nothing);
        # an answer is graded against the chunks it cites (TDD 6).
        if state.get("route") == "draft_email":
            answer = state.get("draft")
            cited = list(state.get("chunks") or [])
        else:
            answer = state.get("answer")
            cited = _cited_chunks(state)
        chunk_text = "\n\n".join(f"[{chunk['chunk_id']}] {chunk['text']}" for chunk in cited)
        messages: list[AnyMessage] = [
            SystemMessage(GRADE_SYSTEM),
            HumanMessage(grade_user(last_user_text(state), answer, chunk_text)),
        ]
        result = await deps.llm.ainvoke("fast", messages, GradeOutput, request_id=request_id)
        parsed = result if isinstance(result, GradeOutput) else None
        grade = parsed.grade if parsed is not None else "unsupported"
    _logger.info(
        "grade finished",
        extra={
            "node": "grade",
            "event": "grade_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    update: dict[str, Any] = {"grade": grade}
    if grade == "supported" and state.get("route") != "draft_email":
        # A supported RAG answer is final here, so it lands in the thread
        # history as an AIMessage (masked text: model output over masked
        # input). A supported draft appends nothing — the approval node
        # appends the final text once the interrupt is resumed.
        update["messages"] = [AIMessage(content=state.get("answer") or "")]
    return update


def grade_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
