"""The ``guard`` node (TDD 6, M2 Part B).

Labels the masked message ``ok``, ``injection``, ``pii_only`` or
``out_of_scope`` with a fast structured-output call, and reports the
message's language so a refusal that happens before the router still uses
the right language (the CLI's character heuristic misses Turkish without
Turkish-specific characters). Fails closed: a parse error (``None`` from
the wrapper) gives ``out_of_scope`` and keeps the caller's language.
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
from app.graph.prompts import GUARD_SYSTEM
from app.graph.state import AgentState
from app.logging import get_logger

_logger = get_logger("graph")

GuardLabel = Literal["ok", "injection", "pii_only", "out_of_scope"]
Language = Literal["tr", "en"]


class GuardOutput(BaseModel):
    """Structured output of the guard call (TDD 6)."""

    label: GuardLabel
    language: Language


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    messages: list[AnyMessage] = [
        SystemMessage(GUARD_SYSTEM),
        HumanMessage(last_user_text(state)),
    ]
    result = await deps.llm.ainvoke("fast", messages, GuardOutput, request_id=request_id)
    parsed = result if isinstance(result, GuardOutput) else None
    if parsed is None:
        # Fail closed: a parse error labels the message out_of_scope (M2
        # spec). The language stays whatever the caller detected, so the
        # refusal still has a language.
        update: dict[str, Any] = {"guard_label": "out_of_scope"}
    else:
        update = {"guard_label": parsed.label, "language": parsed.language}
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
