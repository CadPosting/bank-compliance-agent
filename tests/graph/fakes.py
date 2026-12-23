"""Shared fakes for the graph tests (M2 Part B, spec: X-M2-1).

A fake gateway queues scripted results for ``ainvoke`` and tool-bound
scripted results for ``ainvoke_with_tools`` (M3 Part A), recording every
call, and a fake vector store returns fixed (document, score) pairs. No
network, no database, no real model calls.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.config import Settings
from app.graph.deps import Deps, local_today
from app.mcp_client import McpTools


class FakeLlm:
    """Queued results for ``ainvoke`` and ``ainvoke_with_tools``; records calls.

    The ``tool_agent`` node's ``create_agent`` loop runs every model call
    through ``ainvoke_with_tools`` (the wrapper adapter); graph tests script
    those results with :func:`ai` or a tool-call message, so no real model
    call happens.
    """

    def __init__(
        self, results: list[Any] | None = None, tool_results: list[Any] | None = None
    ) -> None:
        self.results: list[Any] = list(results or [])
        self.calls: list[tuple[str, type | None]] = []
        self.queries: list[str] = []
        #: One entry per tool-bound call: (role, tool names seen).
        self.tool_calls: list[tuple[str, list[str]]] = []
        self._tool_results: list[Any] = list(tool_results or [])

    async def ainvoke(
        self,
        role: str,
        messages: list[Any],
        schema: type | None = None,
        *,
        request_id: str | None = None,
    ) -> Any:
        self.calls.append((role, schema))
        if not self.results:
            raise AssertionError(f"FakeLlm ran out of scripted results ({role})")
        return self.results.pop(0)

    async def ainvoke_with_tools(
        self,
        role: str,
        messages: list[Any],
        tools: list[Any],
        *,
        request_id: str | None = None,
    ) -> Any:
        self.tool_calls.append((role, [getattr(t, "name", repr(t)) for t in tools]))
        if not self._tool_results:
            raise AssertionError("FakeLlm ran out of scripted tool results")
        return self._tool_results.pop(0)

    async def aembed_query(self, text: str, *, request_id: str | None = None) -> list[list[float]]:
        self.queries.append(text)
        return [[0.0] * 768]


class FakeStore:
    """Returns fixed (document, score) pairs for a query vector."""

    def __init__(self, results: list[tuple[Document, float]] | None = None) -> None:
        self._results = results if results is not None else _default_results()

    async def asimilarity_search_with_score_by_vector(
        self, embedding: list[float], *, k: int
    ) -> list[tuple[Document, float]]:
        # Results are given as similarity; PGVector returns cosine distance.
        return [(doc, 1.0 - sim) for doc, sim in self._results[:k]]


def _default_results() -> list[tuple[Document, float]]:
    doc = Document(
        page_content="Kredi notasyonu hakkında bilgi.",
        metadata={
            "chunk_id": "chunk-1",
            "doc_id": "sample-tr",
            "page": 3,
            "heading": "Notasyon",
        },
    )
    return [(doc, 0.9)]


def ai(text: str) -> AIMessage:
    """A chat result with text content, like the wrapper returns."""
    return AIMessage(content=text)


def tool_call(name: str, args: dict[str, Any]) -> AIMessage:
    """A tool-call message, like the provider returns before the tool runs."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call-1"}])


def make_deps(
    llm: FakeLlm,
    store: FakeStore | None = None,
    mcp_tools: list[Any] | None = None,
    mcp: McpTools | None = None,
    clock: Callable[[], date] | None = None,
) -> Deps:
    """Deps with placeholder settings; pair with the ``full_env`` fixture."""
    settings = Settings(_env_file=None)
    return Deps(
        llm=llm,
        store=store or FakeStore(),
        settings=settings,
        mcp_tools=mcp_tools or (),
        mcp=mcp,
        clock=clock or local_today,
    )
