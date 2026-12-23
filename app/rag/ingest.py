"""Ingest the manifest's documents into the chunk store (M1 spec).

``ingest`` loads the manifest, extracts and chunks every document, scans the
chunks for injection-like strings (SEC-2, logged, chunks still ingested),
embeds them through the injected wrapper's async document-embedding API and
replaces each document in the store. Documents removed from the manifest
lose their chunks.

CLI: ``python -m app.rag.ingest``. The embeddings wrapper (``app.llm.Llm``)
is injected, never built inside :func:`ingest`; only the CLI builds one, so
the model id, the 768-dim width and the batching limits come from the same
place as every other embedding call.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.config import get_settings
from app.logging import get_logger, setup_logging
from app.rag.chunking import Chunk, chunk_pages
from app.rag.extract import extract_pages
from app.rag.manifest import load_manifest
from app.rag.scan import flag_injections
from app.rag.store import ChunkStore, PgChunkStore, StoredChunk

_DEFAULT_MANIFEST = Path("data/sources/manifest.yaml")
_INGEST_NODE = "ingest"


class IngestError(RuntimeError):
    """Raised when a document cannot be ingested."""


class EmbeddingWrapper(Protocol):
    """The async document-embedding API ingest needs (``app.llm.Llm``).

    Ingest must go through the wrapper, not a bare embeddings model, so
    every provider request passes the limiters, the daily cap, the timeout
    and the retries (round-2 review finding, docs/LOG.md).
    """

    async def aembed_documents(
        self, texts: list[str], *, request_id: str | None = None
    ) -> list[list[float]]: ...


@dataclass(frozen=True)
class IngestReport:
    """What one ingest run did: documents, chunks stored, chunks flagged."""

    docs: int
    chunks: int
    flagged: int


def _to_stored(chunk: Chunk, vector: list[float]) -> StoredChunk:
    return StoredChunk(
        chunk_id=chunk.chunk_id,
        text=chunk.text,
        vector=vector,
        metadata=chunk.model_dump(),
    )


async def ingest(
    manifest_path: Path, store: ChunkStore, embeddings: EmbeddingWrapper
) -> IngestReport:
    """Ingest every manifest document into ``store`` via the wrapper."""
    logger = get_logger("rag.ingest")
    entries = load_manifest(manifest_path)
    logger.info(
        "ingest started",
        extra={"event": "ingest_started", "node": _INGEST_NODE},
    )
    total_chunks = 0
    total_flagged = 0
    for entry in entries:
        source = manifest_path.parent / entry.file
        pages = extract_pages(source)
        chunks = chunk_pages(entry, pages)
        if not chunks:
            raise IngestError(f"document produced no chunks: {entry.doc_id}")
        total_flagged += len(flag_injections(chunks))
        vectors = await embeddings.aembed_documents([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise IngestError(f"embedding count mismatch for {entry.doc_id}")
        store.replace_document(
            entry.doc_id,
            [_to_stored(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)],
        )
        total_chunks += len(chunks)
    store.delete_missing(keep_doc_ids={entry.doc_id for entry in entries})
    logger.info(
        "ingest finished",
        extra={"event": "ingest_finished", "node": _INGEST_NODE},
    )
    return IngestReport(docs=len(entries), chunks=total_chunks, flagged=total_flagged)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ingest the manifest into Postgres."""
    parser = argparse.ArgumentParser(description="Ingest source documents into pgvector.")
    parser.add_argument(
        "--manifest", type=Path, default=_DEFAULT_MANIFEST, help="path to manifest.yaml"
    )
    args = parser.parse_args(argv)
    setup_logging()
    try:
        settings = get_settings()
        # Both models are built here, never inside ingest(), and always
        # through app.llm (review findings, docs/LOG.md): the store gets
        # the langchain model PGVector needs for retrieval, ingest gets the
        # Llm wrapper so its embedding calls pass the limiters and the cap.
        from app.llm import Llm
        from app.llm import embeddings as build_embeddings

        embed_model = build_embeddings(settings)
        store = PgChunkStore(
            connection=settings.database_url_sqlalchemy,
            embeddings=embed_model,
            collection_name=settings.vector_collection,
            embedding_length=settings.embed_dimensions,
        )
        report = asyncio.run(ingest(args.manifest, store, Llm(settings)))
    except Exception as exc:
        get_logger("rag.ingest").error(
            "ingest failed",
            extra={
                "event": "ingest_error",
                "node": _INGEST_NODE,
                "error": type(exc).__name__,
            },
        )
        print(f"ingest failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(f"ingest done: docs={report.docs} chunks={report.chunks} flagged={report.flagged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
