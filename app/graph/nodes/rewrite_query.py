"""The ``rewrite_query`` node (TDD 6, M2 Part B).

One retry only: rewrites the retrieval query from the question and the failed
answer with a smart-model call, and raises ``retries`` by one. An empty model
result keeps the previous query, so the retry still happens with the same
terms.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import last_user_text, message_text, request_id_from
from app.graph.prompts import REWRITE_QUERY_SYSTEM, rewrite_query_user
from app.graph.state import AgentState
from app.logging import get_logger

_logger = get_logger("graph")


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    messages: list[AnyMessage] = [
        SystemMessage(REWRITE_QUERY_SYSTEM),
        HumanMessage(rewrite_query_user(last_user_text(state), state.get("answer"))),
    ]
    result = await deps.llm.ainvoke("smart", messages, None, request_id=request_id)
    new_query = message_text(result).strip()
    if not new_query:
        new_query = state.get("query") or last_user_text(state)
    _logger.info(
        "query rewritten",
        extra={
            "node": "rewrite_query",
            "event": "rewrite_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return {"query": new_query, "retries": int(state.get("retries") or 0) + 1}


def rewrite_query_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
