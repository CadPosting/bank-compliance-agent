"""Similarity retrieval with a score threshold (M1 spec, TDD section 6).

Returns only chunks scoring at or above the threshold, with their metadata.
``k`` and ``threshold`` default to the ``RETRIEVAL_K`` and
``RETRIEVAL_SCORE_THRESHOLD`` settings. The query is embedded through the
``Llm`` wrapper (:meth:`Llm.aembed_query`, ``RETRIEVAL_QUERY``), so
retrieval obeys the same limits, daily cap, timeout and retries as every
other model call (round-3 review finding); the store is then searched by
vector and its own embedding model is never called. The wrapper and the
store are injected, so tests use fakes; ``PGVector`` satisfies the store
protocol (``asimilarity_search_with_score_by_vector``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.documents import Document

from app.config import get_settings


class QueryEmbedder(Protocol):
    """The part of :class:`app.llm.Llm` the retriever needs."""

    async def aembed_query(
        self, text: str, *, request_id: str | None = None
    ) -> list[list[float]]: ...


class VectorSearch(Protocol):
    """The part of a vector store the retriever needs."""

    async def asimilarity_search_with_score_by_vector(
        self, embedding: list[float], *, k: int
    ) -> list[tuple[Document, float]]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved chunk above the threshold, with its metadata."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any]


async def retrieve(
    query: str,
    llm: QueryEmbedder,
    store: VectorSearch,
    k: int | None = None,
    threshold: float | None = None,
    *,
    request_id: str | None = None,
) -> list[RetrievedChunk]:
    """Embed ``query`` through the wrapper, search ``store`` by vector, and
    return chunks scoring at or above ``threshold``.

    ``request_id`` is forwarded to the embedding call so the wrapper's log
    lines correlate with the graph run (M2 Part B review).
    """
    effective_k = k
    effective_threshold = threshold
    # Settings are only read for values the caller omitted, so a caller that
    # passes both does not fail on unrelated missing secrets.
    if effective_k is None or effective_threshold is None:
        settings = get_settings()
        if effective_k is None:
            effective_k = settings.retrieval_k
        if effective_threshold is None:
            effective_threshold = settings.retrieval_score_threshold
    vectors = await llm.aembed_query(query, request_id=request_id)
    results = await store.asimilarity_search_with_score_by_vector(vectors[0], k=effective_k)
    # PGVector's default strategy returns cosine *distance* (0 = identical, lower
    # is better). Convert to similarity so "score >= threshold" keeps the best.
    results = [(doc, 1.0 - distance) for doc, distance in results]
    return [
        RetrievedChunk(
            chunk_id=str(doc.metadata.get("chunk_id", "")),
            doc_id=str(doc.metadata.get("doc_id", "")),
            text=doc.page_content,
            score=score,
            metadata=dict(doc.metadata),
        )
        for doc, score in results
        if score >= effective_threshold
    ]
