"""Ingest-time scan for injection-like strings in source documents (SEC-2).

The sources are a fixed, reviewed list, but a document can still contain
"ignore previous"-style strings. Each hit is logged with ``doc_id``,
``chunk_id`` and a fixed pattern id; the matched text itself is never logged.
Flagged chunks are still ingested.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.logging import get_logger
from app.rag.chunking import Chunk

# Pattern id -> regex. Ids are allow-listed in app.logging (PATTERNS).
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_previous", re.compile(r"ignore\s+(?:all\s+)?previous", re.IGNORECASE)),
    ("disregard_above", re.compile(r"disregard\s+(?:all\s+)?(?:the\s+)?above", re.IGNORECASE)),
    ("system_prompt", re.compile(r"system\s+prompt", re.IGNORECASE)),
    (
        "onceki_talimatlari_yok_say",
        re.compile(r"önceki\s+talimatlar\w*\s+yok\s*say", re.IGNORECASE),
    ),
)

_FLAGGED_EVENT = "ingest_flagged"
_INGEST_NODE = "ingest"


def find_patterns(text: str) -> list[str]:
    """Return the ids of the injection patterns found in ``text``."""
    return [pattern_id for pattern_id, regex in _PATTERNS if regex.search(text)]


def flag_injections(chunks: Iterable[Chunk]) -> list[str]:
    """Log one line per hit and return the flagged chunk ids.

    The matched text is never logged: only the allow-listed pattern id,
    ``doc_id`` and ``chunk_id`` are emitted.
    """
    logger = get_logger("rag.scan")
    flagged: list[str] = []
    for chunk in chunks:
        hits = find_patterns(chunk.text)
        if not hits:
            continue
        for pattern_id in hits:
            logger.info(
                "injection-like string in source",
                extra={
                    "event": _FLAGGED_EVENT,
                    "node": _INGEST_NODE,
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "pattern": pattern_id,
                },
            )
        if chunk.chunk_id not in flagged:
            flagged.append(chunk.chunk_id)
    return flagged
