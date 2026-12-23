"""Article-aware chunking (TDD section 5.1, M1 spec).

Split on article headings (``Madde N``, ``MADDE N``, ``Article N``) first,
then ``RecursiveCharacterTextSplitter`` at 1,000 chars with 150 overlap.
``heading`` is the article line the chunk belongs to, or ``None`` for text
before the first heading. The chunk id is ``f"{doc_id}:p{page}:c{index}"``
with ``index`` counting within the page, so ids are deterministic and ingest
is idempotent (IN-1).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.rag.manifest import LOG_ID_MAX_LENGTH, ManifestEntry

_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 150


class Chunk(BaseModel):
    """One stored chunk, metadata per TDD section 5.1."""

    chunk_id: str
    doc_id: str
    title: str
    language: str
    page: int
    heading: str | None = None
    source_url: str
    ingested_at: str
    text: str = Field(min_length=1)


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return re.match(r"(?i)^(?:madde|article)\s+\d+\b", stripped) is not None


def split_articles(text: str) -> list[tuple[str | None, str]]:
    """Split text into ``(heading, body)`` sections on article headings.

    The text before the first heading forms one section with ``heading=None``.
    Each section's body includes its heading line, so a chunk keeps context.
    """
    sections: list[tuple[str | None, str]] = []
    current: tuple[str | None, str] | None = None
    for line in text.splitlines():
        if _is_heading(line):
            if current is not None:
                sections.append(current)
            current = (line.strip(), line.strip() + "\n")
        elif current is None:
            current = (None, line + "\n")
        else:
            heading, body = current
            current = (heading, body + line + "\n")
    if current is not None:
        sections.append(current)
    return sections


def chunk_pages(entry: ManifestEntry, pages: list[tuple[int, str]]) -> list[Chunk]:
    """Chunk extracted pages into :class:`Chunk` objects with stable ids."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=_CHUNK_SIZE, chunk_overlap=_CHUNK_OVERLAP)
    ingested_at = datetime.now(UTC).date().isoformat()
    chunks: list[Chunk] = []
    for page, text in pages:
        index = 0
        for heading, body in split_articles(text):
            for piece in splitter.split_text(body):
                if not piece.strip():
                    continue
                chunk_id = f"{entry.doc_id}:p{page}:c{index}"
                if len(chunk_id) > LOG_ID_MAX_LENGTH:
                    # A longer id is emitted as ``invalid`` in scan logs.
                    raise ValueError(
                        f"chunk id exceeds {LOG_ID_MAX_LENGTH} characters: {chunk_id!r}"
                    )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=entry.doc_id,
                        title=entry.title,
                        language=entry.language,
                        page=page,
                        heading=heading,
                        source_url=entry.source_url,
                        ingested_at=ingested_at,
                        text=piece,
                    )
                )
                index += 1
    return chunks
