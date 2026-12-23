"""The ``approval`` node (TDD 6, M3 Part B).

The graph pauses here with ``interrupt({"draft": ...})`` (TDD 1.3: drafts are
only sent inside the interrupt event) and waits for the resume value
``{"action": "approve"|"edit"|"reject", "text"?: str}``:

- ``approve``: the draft becomes the final text;
- ``edit``: the edited text becomes the final text, masked through
  ``mask_pii`` at the resume boundary (TDD 1.4). The CLI and the API mask
  before ``Command(resume=...)``; this node masks again so the graph itself
  never stores raw personal data even if a caller forgets — masking
  already-masked text is a no-op;
- ``reject``: a short "not sent" message. An unknown or missing action fails
  closed to the same rejection (M2 rule: fail closed).

Every case sets ``approval`` (``approved`` / ``edited`` / ``rejected``) and
returns the final text as ``answer``: the CLI and the API print exactly that
field, and the refusal texts live in :data:`app.graph.prompts.REFUSALS` so
evals detect them.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig
from langgraph.types import interrupt

from app.graph.deps import Deps
from app.graph.nodes._util import request_id_from
from app.graph.prompts import refusal_text
from app.graph.state import AgentState
from app.logging import get_logger
from app.pii import mask_pii

_logger = get_logger("graph")

Approval = Literal["approved", "edited", "rejected"]


def _decision(state: AgentState) -> tuple[Approval, str | None]:
    """The resume value as ``(approval, edited text)``, failing closed to reject."""
    raw: Any = interrupt({"draft": state.get("draft")})
    decision: dict[str, Any] = raw if isinstance(raw, dict) else {}
    action = decision.get("action")
    language: Literal["tr", "en"] = state.get("language") or "tr"
    if action == "approve":
        return "approved", None
    if action == "edit":
        return "edited", str(decision.get("text") or "")
    return "rejected", refusal_text("draft_rejected", language)


async def _run(state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    approval, edited = _decision(state)
    language: Literal["tr", "en"] = state.get("language") or "tr"
    if approval == "approved":
        answer = state.get("draft") or ""
    elif approval == "edited":
        # Masked here as well as at the CLI/API boundary (TDD 1.4).
        answer = mask_pii(edited or "")
    else:
        answer = edited or refusal_text("draft_rejected", language)
    _logger.info(
        "approval decided",
        extra={
            "node": "approval",
            "event": "approval_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return {
        "answer": answer,
        "approval": approval,
        # The final text (approved draft, edited text or "not sent") lands in
        # the thread history as an AIMessage, exactly once — a supported draft
        # appended nothing at grade time.
        "messages": [AIMessage(content=answer)],
    }


def approval_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function.

    The node needs no dependencies (the resume value carries the decision),
    but it follows the ``*_node(deps)`` factory pattern like every other
    node.
    """
    del deps  # the approval node calls no model and no store

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(state, request_id_from(config))

    return node
