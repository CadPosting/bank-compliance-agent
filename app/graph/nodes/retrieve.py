"""The ``retrieve`` node (TDD 6, M2 Part B).

Runs the M1 retriever (:func:`app.rag.retriever.retrieve`) through the
injected dependencies: ``k`` and the score threshold come from settings, the
query is embedded through the wrapper, and the store is searched by vector.
The result is mapped to the graph's ``RetrievedChunk`` state type.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph._node import _NodeWithConfig

from app.graph.deps import Deps
from app.graph.nodes._util import request_id_from
from app.graph.state import AgentState, RetrievedChunk
from app.logging import get_logger
from app.rag.retriever import retrieve as retrieve_chunks

_logger = get_logger("graph")


def _to_state_chunk(chunk: Any) -> RetrievedChunk:
    """Map the retriever's chunk to the graph state chunk (TDD 6).

    ``page`` and ``heading`` live in the store's metadata (app.rag.chunking);
    a missing or non-int page becomes ``None`` and renders without a page.
    """
    page = chunk.metadata.get("page")
    heading = chunk.metadata.get("heading")
    state_chunk = RetrievedChunk(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        page=page if isinstance(page, int) else None,
        heading=heading if isinstance(heading, str) else None,
        text=chunk.text,
        score=chunk.score,
    )
    source_url = chunk.metadata.get("source_url")
    if isinstance(source_url, str) and source_url:
        state_chunk["source_url"] = source_url
    return state_chunk


async def _run(deps: Deps, state: AgentState, request_id: str | None) -> dict[str, Any]:
    started = time.monotonic()
    try:
        results = await retrieve_chunks(
            state["query"],
            deps.llm,
            deps.store,
            k=deps.settings.retrieval_k,
            threshold=deps.settings.retrieval_score_threshold,
            request_id=request_id,
        )
    except Exception:
        # M2 Part B review: a retrieval failure needs a node-level log with
        # the request id. Only the exception class name is logged, never raw
        # text; the error still propagates to the caller.
        _logger.error(
            "retrieve failed",
            extra={
                "node": "retrieve",
                "event": "retrieve_error",
                "duration_ms": (time.monotonic() - started) * 1000,
                **({"request_id": request_id} if request_id is not None else {}),
            },
        )
        raise
    chunks = [_to_state_chunk(chunk) for chunk in results]
    _logger.info(
        "retrieve finished",
        extra={
            "node": "retrieve",
            "event": "retrieve_done",
            "duration_ms": (time.monotonic() - started) * 1000,
            **({"request_id": request_id} if request_id is not None else {}),
        },
    )
    return {"chunks": chunks}


def retrieve_node(deps: Deps) -> _NodeWithConfig[AgentState]:
    """Bind ``deps`` and return the LangGraph node function."""

    async def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return await _run(deps, state, request_id_from(config))

    return node
