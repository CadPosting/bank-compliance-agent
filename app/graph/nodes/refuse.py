"""The ``refuse`` node (TDD 6, M2 Part B).

The final message: a fixed refusal text per reason, in the user's language
(:func:`app.graph.prompts.refusal_text`). The reason comes from the state,
never from the model:

- ``not_found`` set by the ``answer`` node: the chunks did not contain the
  answer (EP-M4-4);
- ``guard_label`` ``injection`` / ``pii_only`` / ``out_of_scope``: the guard
  refused the message;
- ``grade`` ``unsupported``: the answer failed the grader and the retry was
  used (or the marker was unknown);
- ``route`` ``tool`` / ``draft_email``: failsafe branches left from M2 — M3
  routes both elsewhere (``tool_agent``, and ``draft_email`` through
  ``retrieve`` → ``draft``, whose failed grade refuses as ``unsupported``);
  reaching here means the state is inconsistent, and ``not_available_yet``
  is the safe answer;
- anything else: ``out_of_scope`` as the safe default.

The refusal also clears ``citations``: a refusal after two unsupported
answers must not print the rejected answer's citations as its sources
(M2 Part B review).
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import request_id_from
from app.graph.prompts import RefusalReason, refusal_text
from app.graph.state import AgentState
from app.logging import get_logger

_logger = get_logger("graph")


def refusal_reason(state: AgentState) -> RefusalReason:
    """The refusal reason the state implies (TDD 6: ``guard_label`` or grade)."""
    if state.get("not_found"):
        # EP-M4-4: the answer node saw the fixed NOT_FOUND token.
        return "not_found"
    label = state.get("guard_label")
    if label == "injection":
        return "injection"
    if label == "pii_only":
        return "pii_only"
    if label == "out_of_scope":
        return "out_of_scope"
    if state.get("grade") == "unsupported":
        return "unsupported"
    route = state.get("route")
    if route == "tool" or route == "draft_email":
        return "not_available_yet"
    return "out_of_scope"


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    reason = refusal_reason(state)
    language: Literal["tr", "en"] = state.get("language") or "tr"
    text = refusal_text(reason, language)
    _logger.info(
        "turn refused",
        extra={
            "node": "refuse",
            "event": "refused",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return {"answer": text, "citations": [], "messages": [AIMessage(content=text)]}


def refuse_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
