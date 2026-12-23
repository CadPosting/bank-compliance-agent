"""The ``router`` node (TDD 6, M2 Part B).

Sets ``route`` (``rag``, ``tool``, ``out_of_scope``, ``draft_email``),
``language`` and the retrieval ``query`` with a fast structured-output call.
Fails closed: a parse error gives ``out_of_scope`` (recorded as
``guard_label`` so ``refuse`` picks the matching text) and no route.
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
from app.graph.prompts import ROUTER_SYSTEM
from app.graph.state import AgentState
from app.logging import get_logger

_logger = get_logger("graph")

Route = Literal["rag", "tool", "out_of_scope", "draft_email"]
Language = Literal["tr", "en"]


class RouterOutput(BaseModel):
    """Structured output of the router call (TDD 6)."""

    route: Route
    language: Language
    query: str


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    messages: list[AnyMessage] = [
        SystemMessage(ROUTER_SYSTEM),
        HumanMessage(last_user_text(state)),
    ]
    result = await deps.llm.ainvoke("fast", messages, RouterOutput, request_id=request_id)
    parsed = result if isinstance(result, RouterOutput) else None
    if parsed is None:
        # Fail closed: out_of_scope, and the guard edge already passed, so
        # the router edge reads route=None and sends the turn to refuse.
        update: dict[str, Any] = {"route": None, "guard_label": "out_of_scope"}
    else:
        update = {
            "route": parsed.route,
            "language": parsed.language,
            "query": parsed.query,
        }
    _logger.info(
        "router finished",
        extra={
            "node": "router",
            "event": "router_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return update


def router_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
