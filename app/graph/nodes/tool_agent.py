"""The ``tool_agent`` node (TDD 6, M3 Part A).

Answers questions that need live data with a ``create_agent`` loop: the
``smart`` model through :class:`~app.llm.WrappedChatModel`, which routes
every agent model call through the :class:`~app.llm.Llm` wrapper (TDD 2.1),
plus the MCP tools. The tools come from ``deps.mcp_tools`` (graph tests
inject fakes) or, in production, from the owned lazy session ``deps.mcp``
(:meth:`app.mcp_client.McpTools.get`), which starts the server child only
for a tool request and keeps one child alive across requests. With neither,
the node answers with the localized tool-error text.

The answer states the rate, the date and the source the tool reports. The
system prompt is built per turn from ``deps.clock`` and states today's date,
so a relative question ("last Friday") can be resolved into a date. When
a tool result carries an ``error`` field, the node returns the fixed
tool-error text in the user's language instead (TL-3). When the agent
finished without calling any tool (a near-miss question the router sent here
anyway), the node returns the fixed ``out_of_scope`` refusal instead of the
model's free text (EP-M4-4). A tool-loading or
transport failure is caught, logged with the node and request id, and
answered with the same localized tool-error text: a failure gives a clear
message, never a crash and never a raw exception.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import last_user_text, message_text, request_id_from
from app.graph.prompts import refusal_text, tool_agent_system, tool_error_text
from app.graph.state import AgentState
from app.llm import WrappedChatModel
from app.logging import get_logger

_logger = get_logger("graph")


def _messages(result: Any) -> list[Any]:
    """The message list of an agent result (a state dict or an object)."""
    if isinstance(result, dict):
        return list(result.get("messages") or [])
    return list(getattr(result, "messages", None) or [])


def _tool_called(result: Any) -> bool:
    """True when any tool ran (a tool message is in the agent result).

    EP-M4-4: an agent that finished without calling any tool answered the
    question in its own free text; the node replaces it with the fixed
    out_of_scope refusal instead.
    """
    return any(getattr(message, "type", None) == "tool" for message in _messages(result))


def _tool_failed(result: Any) -> bool:
    """True when any tool message in the agent result reports an error."""
    for message in _messages(result):
        if getattr(message, "type", None) != "tool":
            continue
        content = getattr(message, "content", "")
        text = content if isinstance(content, str) else message_text(content)
        if '"error"' in text:
            return True
    return False


def _final_text(result: Any) -> str:
    """The text of the agent's last message."""
    messages = _messages(result)
    if not messages:
        return ""
    return message_text(messages[-1])


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    language: Literal["tr", "en"] = state.get("language") or "tr"
    try:
        tools = list(deps.mcp_tools)
        if not tools and deps.mcp is not None:
            # The owned session starts lazily, here: a startup failure is
            # caught below and answered with the localized tool-error text.
            tools = await deps.mcp.get()
        if not tools:
            # No owned session and no injected tools: treat as unavailable.
            raise RuntimeError("no MCP tools configured")
        model = WrappedChatModel(deps.llm, "smart", request_id)
        agent = create_agent(
            model,
            tools,
            # The prompt carries today's date (deps.clock), so the agent can
            # turn "last Friday" into the ISO date the tool expects.
            system_prompt=tool_agent_system(deps.clock()),
            name="tool_agent",
        )
        result = await agent.ainvoke({"messages": [HumanMessage(last_user_text(state))]})
    except Exception as exc:  # noqa: BLE001 - tool loading or transport failed
        # CLAUDE.md: errors are logged with request id and node, never with
        # raw text; the user gets the localized tool-error message (TL-3).
        _logger.error(
            "tool agent failed",
            extra={
                "node": "tool_agent",
                "event": "tool_error",
                "error": type(exc).__name__,
                "duration_ms": (time.monotonic() - started) * 1000,
                **({"request_id": request_id} if request_id is not None else {}),
            },
        )
        error_text = tool_error_text(language)
        return {"answer": error_text, "citations": [], "messages": [AIMessage(content=error_text)]}
    if not _tool_called(result):
        # EP-M4-4: no tool ran — the fixed out_of_scope refusal replaces the
        # model's free text.
        answer = refusal_text("out_of_scope", language)
        event = "out_of_scope_no_tool"
    elif _tool_failed(result):
        answer = tool_error_text(language)
        event = "tool_error"
    else:
        answer = _final_text(result)
        event = "tool_answered"
    _logger.info(
        "tool agent finished",
        extra={
            "node": "tool_agent",
            "event": event,
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    # The tool answer (or the tool-error text) is final: it lands in the
    # thread history as an AIMessage, exactly once.
    return {"answer": answer, "citations": [], "messages": [AIMessage(content=answer)]}


def tool_agent_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
