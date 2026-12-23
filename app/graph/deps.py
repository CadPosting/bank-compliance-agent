"""Injected dependencies for the graph nodes (M2 Part B).

The nodes never build their own models or store: everything comes from one
:class:`Deps` dataclass, so graph tests inject fakes and no real model call
happens (TDD 1.2, M2 spec Part B). :class:`app.llm.Llm` satisfies
:class:`ModelGateway`, and ``PGVector`` satisfies the retriever's
:class:`~app.rag.retriever.VectorSearch` protocol.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, AnyMessage
from pydantic import BaseModel

from app.config import Settings
from app.graph.prompts import TOOL_AGENT_TZ
from app.llm import Role
from app.mcp_client import McpTools
from app.rag.retriever import VectorSearch


def local_today() -> date:
    """Today in the assistant's timezone (:data:`app.graph.prompts.TOOL_AGENT_TZ`).

    The default :attr:`Deps.clock`: the ``tool_agent`` node states this date
    in the agent's system prompt, so a question about "last Friday" can be
    turned into a date by the tool.
    """
    return datetime.now(ZoneInfo(TOOL_AGENT_TZ)).date()


class ModelGateway(Protocol):
    """The part of :class:`app.llm.Llm` the nodes need: chat calls, tool-bound
    chat calls and query embeddings, all through the wrapper's limits, cap and
    timeout."""

    async def ainvoke(
        self,
        role: Role,
        messages: list[AnyMessage],
        schema: type[BaseModel] | None = None,
        *,
        request_id: str | None = None,
    ) -> AIMessage | BaseModel: ...

    async def ainvoke_with_tools(
        self,
        role: Role,
        messages: list[AnyMessage],
        tools: Sequence[Any],
        *,
        request_id: str | None = None,
    ) -> AIMessage:
        """One tool-bound call through the wrapper (M3 Part A): the
        ``tool_agent`` node's ``create_agent`` loop runs on
        ``WrappedChatModel``, which calls this for every agent model call."""
        ...

    async def aembed_query(
        self, text: str, *, request_id: str | None = None
    ) -> list[list[float]]: ...


@dataclass(frozen=True)
class Deps:
    """Everything a node needs: the model wrapper, the vector store and the
    settings (retrieval ``k`` and the score threshold).

    ``mcp_tools`` carries ready-made MCP tools for ``tool_agent`` (M3 Part
    A; graph tests inject fakes). ``mcp`` carries the owned, lazily started
    MCP session (M3 Part A round-2 review): ``tool_agent`` awaits
    ``mcp.get()`` only for a tool request, so a non-tool route never starts
    the child process. When both are empty the node falls back to the
    no session: ``tool_agent`` then answers with the tool-error text.
    """

    llm: ModelGateway
    store: VectorSearch
    settings: Settings
    mcp_tools: Sequence[Any] = field(default_factory=tuple)
    mcp: McpTools | None = None
    #: The clock ``tool_agent`` reads today's date from (M3 review: the tool
    #: asks for an ISO date when the user names one, and the agent needs the
    #: current date to resolve "last Friday"). Tests inject a fixed date.
    clock: Callable[[], date] = local_today
