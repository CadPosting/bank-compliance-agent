"""Chunk storage (TDD section 5.1, M1 spec).

:code:`ChunkStore` is the protocol the ingest code programs against; tests use
an in-memory fake. :class:`PgChunkStore` runs on ``langchain-postgres``
(``PGVector``) and replaces each document inside one transaction: delete all
rows with its ``doc_id``, then insert the new ones (TDD 5.1 re-ingest).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.engine import Engine


class StoreError(RuntimeError):
    """Raised when a store operation fails."""


class StoredChunk(BaseModel):
    """A chunk ready to store: text, embedding vector and metadata."""

    chunk_id: str
    text: str
    vector: list[float]
    metadata: dict[str, Any]


class ChunkStore(Protocol):
    """Storage the ingest pipeline needs (M1 spec)."""

    def replace_document(self, doc_id: str, chunks: list[StoredChunk]) -> None:
        """Replace every stored chunk of ``doc_id`` with ``chunks``."""
        ...

    def delete_missing(self, keep_doc_ids: Iterable[str]) -> None:
        """Delete chunks whose ``doc_id`` is not in ``keep_doc_ids``."""
        ...

    def count(self) -> int:
        """Number of stored chunks in the collection."""
        ...


# Both deletes are scoped to this store's collection: without the collection_id
# filter they would touch rows of every PGVector collection in the database.
_COLLECTION_UUID = "(SELECT uuid FROM langchain_pg_collection WHERE name = :collection)"
_DELETE_BY_DOC = text(
    "DELETE FROM langchain_pg_embedding WHERE cmetadata->>'doc_id' = :doc_id "
    f"AND collection_id = {_COLLECTION_UUID}"
)
_INSERT = text(
    "INSERT INTO langchain_pg_embedding "
    "(id, collection_id, document, cmetadata, embedding) VALUES ("
    ":id, (SELECT uuid FROM langchain_pg_collection WHERE name = :collection), "
    ":document, CAST(:metadata AS JSONB), CAST(:embedding AS vector))"
)
_DELETE_MISSING = text(
    "DELETE FROM langchain_pg_embedding "
    "WHERE NOT (cmetadata->>'doc_id') = ANY(CAST(:keep_doc_ids AS text[])) "
    f"AND collection_id = {_COLLECTION_UUID}"
)
_COUNT = text(
    "SELECT count(*) FROM langchain_pg_embedding e "
    "JOIN langchain_pg_collection c ON e.collection_id = c.uuid "
    "WHERE c.name = :collection"
)


EMBED_DIMENSIONS = 768  # fixed by TDD 2.1 (pgvector HNSW caps at 2,000)


def row_id(collection: str, chunk_id: str) -> str:
    """Table-wide primary key for a chunk. JSON-encoding the pair makes it unambiguous:
    plain "a" + ":" + "b:c" would equal "a:b" + ":" + "c"."""
    return hashlib.sha256(json.dumps([collection, chunk_id]).encode()).hexdigest()


class PgChunkStore:
    """``ChunkStore`` on PGVector. Each document replace is one transaction."""

    def __init__(
        self,
        connection: str,
        embeddings: Embeddings,
        embedding_length: int,
        collection_name: str = "chunks",
    ) -> None:
        if embedding_length != EMBED_DIMENSIONS:
            raise ValueError(f"embedding_length must be {EMBED_DIMENSIONS}, got {embedding_length}")
        self._collection = collection_name
        self._embedding_length = embedding_length
        self._vectorstore = PGVector(
            embeddings=embeddings,
            connection=connection,
            collection_name=collection_name,
            embedding_length=embedding_length,
        )
        engine = self._vectorstore._engine
        if engine is None:  # pragma: no cover - sync mode always has one
            raise StoreError("PgChunkStore requires a sync engine")
        self._engine: Engine = engine

    def replace_document(self, doc_id: str, chunks: list[StoredChunk]) -> None:
        """Replace every chunk of ``doc_id``, in one transaction (TDD 5.1)."""
        for chunk in chunks:
            if len(chunk.vector) != self._embedding_length:
                raise ValueError(
                    f"chunk {chunk.chunk_id} has {len(chunk.vector)} dimensions, "
                    f"expected {self._embedding_length}"
                )
        try:
            with self._engine.begin() as conn:
                conn.execute(
                    _DELETE_BY_DOC,
                    {"doc_id": doc_id, "collection": self._collection},
                )
                for chunk in chunks:
                    conn.execute(
                        _INSERT,
                        {
                            # The row id is a table-wide primary key, so it is
                            # collection-qualified: two collections ingesting the
                            # same document would otherwise collide. ``chunk_id``
                            # stays in the metadata, which is what retrieval reads.
                            "id": row_id(self._collection, chunk.chunk_id),
                            "collection": self._collection,
                            "document": chunk.text,
                            # psycopg has no adapter for a Python dict, so send JSON.
                            "metadata": json.dumps(chunk.metadata, ensure_ascii=False),
                            "embedding": "[" + ",".join(map(str, chunk.vector)) + "]",
                        },
                    )
        except Exception as exc:
            raise StoreError(f"replace_document failed for {doc_id}") from exc

    def delete_missing(self, keep_doc_ids: Iterable[str]) -> None:
        keep = list(keep_doc_ids)
        try:
            with self._engine.begin() as conn:
                conn.execute(
                    _DELETE_MISSING,
                    {"keep_doc_ids": keep, "collection": self._collection},
                )
        except Exception as exc:
            raise StoreError("delete_missing failed") from exc

    def count(self) -> int:
        try:
            with self._engine.connect() as conn:
                row = conn.execute(_COUNT, {"collection": self._collection}).one()
        except Exception as exc:
            raise StoreError("count failed") from exc
        return int(row[0])
