"""The ``answer`` node (TDD 6, M2 Part B).

Answers from the retrieved chunks only, with a smart-model call. The model
cites with ``[n]``, where ``n`` is the chunk's position in the prompt; the
code maps ``[n]`` to the ``chunk_id`` and renders the canonical citation
``[doc_id p.N]``. An ``[n]`` that matches no chunk is kept as-is and recorded
in ``citations`` as ``"[n]"``: the ``grade`` node sees a citation that is not
a chunk id and grades the answer ``unsupported`` (TDD 6).
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import last_user_text, message_text, request_id_from
from app.graph.prompts import ANSWER_SYSTEM, answer_user
from app.graph.state import AgentState, RetrievedChunk
from app.logging import get_logger

_logger = get_logger("graph")

# "[3]" or a list such as "[2, 4]" / "[2,4]" (models do both).
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

#: The fixed token ANSWER_SYSTEM tells the model to output when the chunks do
#: not contain the answer (EP-M4-4). The node maps it (stripped,
#: case-insensitive) to the ``not_found`` refusal reason; the after-answer
#: edge then routes to ``refuse`` and the grader never runs.
NOT_FOUND_TOKEN = "NOT_FOUND"


def render_citations(answer: str, chunks: list[RetrievedChunk]) -> tuple[str, list[str], list[str]]:
    """Map every ``[n]`` marker to its chunk and render ``[doc_id p.N]``.

    Returns the rendered answer, the deduplicated citations (``chunk_id`` in
    first-citation order for the UI/API), and every marker occurrence in order
    (for eval citation counting). An unknown ``[n]`` stays in the text and is
    recorded as ``"[n]"`` in both lists, which the grade node reads as
    unsupported.
    """
    citations: list[str] = []
    occurrences: list[str] = []

    def replace(match: re.Match[str]) -> str:
        return " ".join(one(int(n)) for n in re.findall(r"\d+", match.group(1)))

    def one(index: int) -> str:
        if 1 <= index <= len(chunks):
            chunk = chunks[index - 1]
            chunk_id = str(chunk["chunk_id"])
            occurrences.append(chunk_id)
            if chunk_id not in citations:
                citations.append(chunk_id)
            page = chunk["page"]
            doc_id = chunk["doc_id"]
            return f"[{doc_id} p.{page}]" if page is not None else f"[{doc_id}]"
        marker = f"[{index}]"
        occurrences.append(marker)
        if marker not in citations:
            citations.append(marker)
        return marker

    return _MARKER.sub(replace, answer), citations, occurrences


def is_not_found(text: str) -> bool:
    """True when the model's whole output is just the NOT_FOUND token."""
    return text.strip().upper() == NOT_FOUND_TOKEN


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    chunks = state.get("chunks") or []
    numbered = "\n\n".join(f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, start=1))
    messages: list[AnyMessage] = [
        SystemMessage(ANSWER_SYSTEM),
        HumanMessage(answer_user(numbered, last_user_text(state), state.get("language", "tr"))),
    ]
    result = await deps.llm.ainvoke("smart", messages, None, request_id=request_id)
    answer_numbered = message_text(result)
    if is_not_found(answer_numbered):
        # EP-M4-4: the chunks do not contain the answer. No free-text "not
        # found" sentence: flag the turn so the after-answer edge routes it
        # to ``refuse`` with the fixed ``not_found`` text, without grading.
        _logger.info(
            "answer not found in the chunks",
            extra={
                "node": "answer",
                "event": "answer_not_found",
                "duration_ms": (time.monotonic() - started) * 1000,
                **({"request_id": request_id} if request_id is not None else {}),
            },
        )
        return {
            "answer": None,
            "answer_numbered": answer_numbered,
            "citations": [],
            "citation_occurrences": [],
            "not_found": True,
        }
    answer, citations, occurrences = render_citations(answer_numbered, chunks)
    _logger.info(
        "answer generated",
        extra={
            "node": "answer",
            "event": "answer_generated",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return {
        "answer": answer,
        "answer_numbered": answer_numbered,
        "citations": citations,
        "citation_occurrences": occurrences,
    }


def answer_node(deps: Deps, finalize: bool = False) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function.

    ``finalize`` marks the node as the turn's finalizer: with ``use_grader``
    off, ``answer`` goes straight to END and this node appends the answer to
    the thread history as an AIMessage. With the grader on, ``grade`` does
    that for a supported answer instead.
    """

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        update = await _run(deps, state, request_id_from(config))
        if finalize and not update.get("not_found"):
            # A not_found turn is finalized by ``refuse``, which appends the
            # fixed refusal text instead of the token.
            update["messages"] = [AIMessage(content=update.get("answer") or "")]
        return update

    return node
