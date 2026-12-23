"""The ``router`` node (TDD 6, M2 Part B; SM5 latency fix).

No model call: the guard's classify call already returned the route, so
this node reads it from the state and the turn continues on the edges of
TDD 1.2 unchanged (``rag``/``draft_email`` retrieve, ``tool`` runs the
tool agent, anything else refuses).

Fails closed: a missing or invalid stored route — the guard's classify
parse failed, or the classify result was inconsistent (``ok`` without a
route) — clears the route and labels the turn ``out_of_scope`` so
``after_router`` sends it to ``refuse``.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import request_id_from
from app.graph.state import AgentState
from app.logging import get_logger

_logger = get_logger("graph")

#: The routes ``after_router`` knows; anything else fails closed.
ValidRoutes = ("rag", "tool", "draft_email")


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    update: dict[str, Any] = {}
    if state.get("route") not in ValidRoutes:
        update = {"route": None, "guard_label": "out_of_scope"}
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
    """Bind ``deps`` and return the LangGraph node function.

    ``deps`` is unused now that the router makes no model call; the
    signature stays so :func:`app.graph.build.build_graph` is unchanged.
    """

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
