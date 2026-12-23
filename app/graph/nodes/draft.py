"""The ``draft`` node (TDD 6, M3 Part B).

Writes one customer-facing draft from the retrieved chunks and the request,
with the smart model. The draft holds no PII: the request arrives masked
(TDD 1.4) and the model output is masked here as well, so the state and the
checkpointer never receive personal data through the draft.

The draft is graded like an answer (``grade`` reads it for the ``draft_email``
route); when the grade says ``supported`` the graph goes to ``approval``,
which interrupts with the draft (TDD 1.2).
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import last_user_text, message_text, request_id_from
from app.graph.prompts import DRAFT_SYSTEM, draft_user
from app.graph.state import AgentState
from app.logging import get_logger
from app.pii import mask_pii

_logger = get_logger("graph")


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    chunks = state.get("chunks") or []
    numbered = "\n\n".join(f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, start=1))
    messages: list[AnyMessage] = [
        SystemMessage(DRAFT_SYSTEM),
        HumanMessage(draft_user(numbered, last_user_text(state), state.get("language", "tr"))),
    ]
    result = await deps.llm.ainvoke("smart", messages, None, request_id=request_id)
    draft = mask_pii(message_text(result))
    _logger.info(
        "draft written",
        extra={
            "node": "draft",
            "event": "draft_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return {"draft": draft}


def draft_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
