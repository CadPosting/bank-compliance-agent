"""M1 unit tests for ``PgChunkStore`` SQL, with a fake engine.

No database: a fake engine and connection record the SQL and bound params, so
the tests can check that metadata is sent as JSON text and that every DELETE is
scoped to this store's collection.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import app.rag.store
from app.rag.store import PgChunkStore, StoredChunk, StoreError


class FakeConnection:
    """Records every statement and its bound params."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self._calls = calls

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self._calls.append((str(statement), dict(params or {})))
        return None


class FakeResult:
    def __init__(self, value: int) -> None:
        self._value = value

    def one(self) -> tuple[int]:
        return (self._value,)


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.count_value = 0

    def begin(self) -> FakeConnection:
        return FakeConnection(self.calls)

    def connect(self) -> FakeConnection:
        return FakeConnection(self.calls)

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> FakeResult:
        self.calls.append((str(statement), dict(params or {})))
        return FakeResult(self.count_value)


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 768


@pytest.fixture
def make_store(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build a PgChunkStore whose PGVector never reaches a database."""

    def make(dimensions: int = 768, collection: str = "chunks") -> tuple[PgChunkStore, FakeEngine]:
        engine = FakeEngine()

        class FakeVectorStore:
            def __init__(self, **kwargs: Any) -> None:
                self._engine: Any = engine

        monkeypatch.setattr(app.rag.store, "PGVector", FakeVectorStore)
        store = PgChunkStore(
            connection="postgresql+psycopg://app:app@localhost/agent",
            embeddings=FakeEmbeddings(),
            collection_name=collection,
            embedding_length=dimensions,
        )
        return store, engine

    return make


def _chunk(chunk_id: str = "sample-tr:p1:c0", size: int = 768) -> StoredChunk:
    return StoredChunk(
        chunk_id=chunk_id,
        text="Madde 5 metni.",
        vector=[0.1] * size,
        metadata={"chunk_id": chunk_id, "doc_id": "sample-tr", "heading": None},
    )


def test_metadata_is_sent_as_json_text(make_store: Any) -> None:
    # BLOCKER: psycopg has no adapter for a Python dict, so the param must be
    # JSON text for CAST(:metadata AS JSONB).
    store, engine = make_store()
    store.replace_document("sample-tr", [_chunk()])
    inserts = [call for call in engine.calls if call[0].lstrip().startswith("INSERT")]
    ((statement, params),) = inserts
    assert "CAST(:metadata AS JSONB)" in statement
    metadata = params["metadata"]
    assert isinstance(metadata, str)
    assert json.loads(metadata) == {
        "chunk_id": "sample-tr:p1:c0",
        "doc_id": "sample-tr",
        "heading": None,
    }


def test_every_delete_is_scoped_to_the_collection(make_store: Any) -> None:
    # MAJOR: an unscoped DELETE would remove another collection's rows.
    store, engine = make_store()
    store.replace_document("sample-tr", [_chunk()])
    store.delete_missing(["sample-tr"])
    deletes = [call for call in engine.calls if call[0].lstrip().startswith("DELETE")]
    assert len(deletes) == 2
    for statement, params in deletes:
        assert "collection_id" in statement
        assert "langchain_pg_collection" in statement
        assert params["collection"] == "chunks"


def test_wrong_vector_length_raises_before_writing(make_store: Any) -> None:
    # MAJOR: TDD 2.1 wants 768-dim vectors; the store enforces the width.
    store, engine = make_store(dimensions=768)
    with pytest.raises(ValueError, match="dimensions"):
        store.replace_document("sample-tr", [_chunk(size=3072)])
    assert engine.calls == []


def test_store_requires_embedding_length(monkeypatch: pytest.MonkeyPatch) -> None:
    # MAJOR (round 2): no None default, so a store cannot skip the width check.
    class FakeVectorStore:
        def __init__(self, **kwargs: Any) -> None:
            self._engine: Any = FakeEngine()

    monkeypatch.setattr(app.rag.store, "PGVector", FakeVectorStore)
    with pytest.raises(TypeError):
        PgChunkStore(
            connection="postgresql+psycopg://app:app@localhost/agent",
            embeddings=FakeEmbeddings(),
        )


def test_matching_vector_length_is_accepted(make_store: Any) -> None:
    store, engine = make_store(dimensions=768)
    store.replace_document("sample-tr", [_chunk()])
    assert any(call[0].lstrip().startswith("INSERT") for call in engine.calls)


def test_two_collections_produce_distinct_row_ids(make_store: Any) -> None:
    # MAJOR (round 2): the embedding id is a table-wide primary key, so two
    # collections ingesting the same document must not collide on it.
    store_a, engine_a = make_store(collection="chunks-a")
    store_b, engine_b = make_store(collection="chunks-b")
    store_a.replace_document("sample-tr", [_chunk()])
    store_b.replace_document("sample-tr", [_chunk()])
    params_a = [p for s, p in engine_a.calls if s.lstrip().startswith("INSERT")][0]
    params_b = [p for s, p in engine_b.calls if s.lstrip().startswith("INSERT")][0]
    assert params_a["id"] != params_b["id"]
    # chunk_id stays in the metadata unchanged; retrieval reads it from there.
    assert json.loads(params_a["metadata"])["chunk_id"] == "sample-tr:p1:c0"
    assert json.loads(params_b["metadata"])["chunk_id"] == "sample-tr:p1:c0"


def test_store_failure_is_wrapped(make_store: Any) -> None:
    store, _engine = make_store()

    class Broken(FakeEngine):
        def begin(self) -> FakeConnection:
            raise RuntimeError("down")

    store._engine = Broken()
    with pytest.raises(StoreError, match="replace_document"):
        store.replace_document("sample-tr", [_chunk()])


def test_row_id_is_unambiguous() -> None:
    # MAJOR (round 3): "a" + "b:c:p1:c0" and "a:b" + "c:p1:c0" must not collide.
    assert app.rag.store.row_id("a", "b:c:p1:c0") != app.rag.store.row_id("a:b", "c:p1:c0")


@pytest.mark.parametrize("width", [3, 1536, 3072])
def test_store_rejects_non_768_width(make_store: Any, width: int) -> None:
    with pytest.raises(ValueError, match="768"):
        make_store(dimensions=width)
