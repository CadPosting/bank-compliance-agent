"""M1 unit tests for app.rag.retriever (spec: M1-ingestion.md, Tests).

A fake wrapper and a fake vector store stand in for ``Llm`` and PGVector;
no network, no database.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.rag.retriever import RetrievedChunk, retrieve


class FakeWrapper:
    """Records the query and returns a fixed vector, like ``Llm.aembed_query``."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.request_ids: list[str | None] = []

    async def aembed_query(self, text: str, *, request_id: str | None = None) -> list[list[float]]:
        self.queries.append(text)
        self.request_ids.append(request_id)
        return [[0.0] * 768]


class FakeEmbeddingModel:
    """The store's own embeddings object; must never be called by retrieve."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return [0.0] * 768


class FakeVectorStore:
    """Like PGVector: given (document, similarity) pairs, returns cosine
    *distance* (1 - similarity), lowest first, which is what the real store does."""

    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self._results = results
        self.last_k: int | None = None
        self.last_embedding: list[float] | None = None
        self.embeddings = FakeEmbeddingModel()

    async def asimilarity_search_with_score_by_vector(
        self, embedding: list[float], *, k: int
    ) -> list[tuple[Document, float]]:
        self.last_k = k
        self.last_embedding = embedding
        ranked = sorted(self._results, key=lambda pair: -pair[1])
        return [(doc, 1.0 - sim) for doc, sim in ranked[:k]]


def _doc(chunk_id: str, text: str) -> Document:
    return Document(
        page_content=text,
        metadata={"chunk_id": chunk_id, "doc_id": "sample-tr", "page": 1, "heading": None},
    )


async def test_chunks_below_threshold_are_dropped(full_env: None) -> None:
    # full_env sets RETRIEVAL_SCORE_THRESHOLD=0.25 and RETRIEVAL_K=7.
    store = FakeVectorStore(
        [
            (_doc("sample-tr:p1:c0", "Yüksek skorlu parça."), 0.9),
            (_doc("sample-tr:p1:c1", "Düşük skorlu parça."), 0.1),
            (_doc("sample-tr:p1:c2", "Eşik skoru parçası."), 0.25),
        ]
    )
    wrapper = FakeWrapper()
    results = await retrieve("veri silme", wrapper, store)
    assert [chunk.chunk_id for chunk in results] == ["sample-tr:p1:c0", "sample-tr:p1:c2"]


async def test_the_query_goes_through_the_wrapper_and_by_vector(full_env: None) -> None:
    store = FakeVectorStore([(_doc("sample-tr:p1:c0", "Parça."), 0.9)])
    wrapper = FakeWrapper()
    await retrieve("veri silme", wrapper, store)
    # the wrapper embedded the query ...
    assert wrapper.queries == ["veri silme"]
    # ... and the store was searched by that vector, not by the query text
    assert store.last_embedding == [0.0] * 768


async def test_request_id_is_forwarded_to_the_embedding_call(full_env: None) -> None:
    # M2 Part B review: the retriever must pass the request id on so the
    # wrapper's log lines correlate with the graph run.
    store = FakeVectorStore([(_doc("sample-tr:p1:c0", "Parça."), 0.9)])
    wrapper = FakeWrapper()
    await retrieve("veri silme", wrapper, store, request_id="rid-123")
    assert wrapper.request_ids == ["rid-123"]


async def test_the_store_own_embedding_model_is_never_called(full_env: None) -> None:
    # Round-3 finding: retrieval used to call the store's injected embeddings
    # model directly, bypassing the wrapper's limits, cap, timeout, retries.
    store = FakeVectorStore([(_doc("sample-tr:p1:c0", "Parça."), 0.9)])
    wrapper = FakeWrapper()
    await retrieve("sorgu", wrapper, store)
    assert store.embeddings.calls == [], "the store's own embedding model was called"
    assert wrapper.queries == ["sorgu"]


async def test_explicit_threshold_overrides_settings(full_env: None) -> None:
    store = FakeVectorStore(
        [
            (_doc("sample-tr:p1:c0", "Parça."), 0.6),
            (_doc("sample-tr:p1:c1", "Başka parça."), 0.4),
        ]
    )
    wrapper = FakeWrapper()
    results = await retrieve("sorgu", wrapper, store, k=5, threshold=0.5)
    assert [chunk.chunk_id for chunk in results] == ["sample-tr:p1:c0"]
    assert store.last_k == 5


async def test_k_limits_the_search(full_env: None) -> None:
    store = FakeVectorStore([(_doc(f"sample-tr:p1:c{i}", f"Parça {i}."), 0.9) for i in range(7)])
    wrapper = FakeWrapper()
    results = await retrieve("sorgu", wrapper, store, k=2, threshold=0.0)
    assert len(results) == 2
    assert store.last_k == 2


async def test_retrieved_chunk_carries_metadata(full_env: None) -> None:
    store = FakeVectorStore([(_doc("sample-tr:p3:c1", "Madde 12 metni."), 0.8)])
    wrapper = FakeWrapper()
    (chunk,) = await retrieve("silme", wrapper, store)
    assert isinstance(chunk, RetrievedChunk)
    assert chunk.chunk_id == "sample-tr:p3:c1"
    assert chunk.doc_id == "sample-tr"
    assert chunk.text == "Madde 12 metni."
    assert chunk.score == 0.8
    assert chunk.metadata["page"] == 1


async def test_defaults_come_from_settings(full_env: None) -> None:
    store = FakeVectorStore([(_doc("sample-tr:p1:c0", "Parça."), 0.9)])
    wrapper = FakeWrapper()
    await retrieve("sorgu", wrapper, store)
    # full_env sets RETRIEVAL_K=7, not the default 4.
    assert store.last_k == 7


async def test_explicit_k_and_threshold_skip_settings(clean_env: None) -> None:
    # MINOR: settings are only read for omitted values, so an injected store
    # cannot fail on unrelated missing secrets. clean_env has no secrets, so
    # get_settings() would raise here.
    store = FakeVectorStore([(_doc("sample-tr:p1:c0", "Parça."), 0.9)])
    wrapper = FakeWrapper()
    results = await retrieve("sorgu", wrapper, store, k=1, threshold=0.0)
    assert [chunk.chunk_id for chunk in results] == ["sample-tr:p1:c0"]
    assert store.last_k == 1


async def test_omitted_value_still_needs_settings(clean_env: None) -> None:
    store = FakeVectorStore([(_doc("sample-tr:p1:c0", "Parça."), 0.9)])
    wrapper = FakeWrapper()
    with pytest.raises(Exception, match="GOOGLE_API_KEY"):
        await retrieve("sorgu", wrapper, store, k=1)
