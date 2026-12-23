"""The ``guard`` node (TDD 6, M2 Part B; SM5 latency fix).

One fast structured-output "classify" call replaces the former separate
guard and router calls: it labels the masked message ``ok``, ``injection``,
``pii_only`` or ``out_of_scope``, reports the message's language, and
returns the route (``rag``, ``tool`` or ``draft_email``, null for every
other label) plus the retrieval ``query``. The ``router`` node reads the
stored route instead of calling a model, so one RAG answer costs three
sequential model calls instead of four (PRD SM5).

Fails closed: a parse error (``None`` from the wrapper) gives
``out_of_scope`` with no route and keeps the caller's language, so the
refusal still has a language and the turn never reaches retrieval.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig
from pydantic import BaseModel

from app.graph.deps import Deps
from app.graph.nodes._util import last_user_text, request_id_from
from app.graph.prompts import CLASSIFY_SYSTEM
from app.graph.state import AgentState
from app.logging import get_logger

_logger = get_logger("graph")

GuardLabel = Literal["ok", "injection", "pii_only", "out_of_scope"]
Language = Literal["tr", "en"]
Route = Literal["rag", "tool", "draft_email"]


class ClassifyOutput(BaseModel):
    """Structured output of the single guard+router classify call (TDD 6)."""

    guard_label: GuardLabel
    route: Route | None
    language: Language
    query: str


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    messages: list[AnyMessage] = [
        SystemMessage(CLASSIFY_SYSTEM),
        HumanMessage(last_user_text(state)),
    ]
    result = await deps.llm.ainvoke("fast", messages, ClassifyOutput, request_id=request_id)
    parsed = result if isinstance(result, ClassifyOutput) else None
    if parsed is None:
        # Fail closed: a parse error labels the message out_of_scope with no
        # route (M2 spec). The language stays whatever the caller detected,
        # so the refusal still has a language.
        update: dict[str, Any] = {"guard_label": "out_of_scope", "route": None}
    else:
        update = {
            "guard_label": parsed.guard_label,
            # Only an "ok" message has a route; a refusal never carries one.
            "route": parsed.route if parsed.guard_label == "ok" else None,
            "language": parsed.language,
            # Retrieval embeds the user's own question: the model's rewritten
            # keyword query hurt recall in the final-merged eval (2026-12-23).
            "query": last_user_text(state),
        }
    _logger.info(
        "guard finished",
        extra={
            "node": "guard",
            "event": "guard_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return update


def guard_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
