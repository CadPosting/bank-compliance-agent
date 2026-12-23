"""JSON-lines logging to stdout (TDD section 11).

Each line is one JSON object with ``ts``, ``level``, and whichever of
``request_id``, ``thread_id``, ``node``, ``event``, ``duration_ms`` and
``error`` were supplied as ``extra`` fields. Only that allow-list is ever
written: raw user text (the ``user_text`` extra) is dropped, and any other
extra key is ignored.

Emitted values are restricted to allow-listed sets or parsed identifiers, so
free-form text, phone numbers and short secrets cannot leak:

- ``event`` must be in :data:`EVENTS`, ``node`` in :data:`NODES``, ``pattern``
  in :data:`PATTERNS` and ``error`` in :data:`ERROR_CODES` (callers pass
  ``type(exc).__name__``, never ``str(exc)``);
- ``request_id`` and ``thread_id`` are emitted only if they parse as UUIDs;
- ``doc_id`` and ``chunk_id`` are emitted only if they are identifier-shaped
  (``[A-Za-z0-9_.:-]``, max 64 chars);
- ``duration_ms`` must be a number.

Anything else is emitted as ``invalid`` rather than sanitized, because
sanitizing free text can still leak.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from datetime import UTC, datetime
from typing import Any

# Fields written to each log line, in this order. Only these are emitted.
_LOG_FIELDS = (
    "ts",
    "level",
    "request_id",
    "thread_id",
    "node",
    "event",
    "doc_id",
    "chunk_id",
    "pattern",
    "duration_ms",
    "error",
)

_ROOT_LOGGER_NAME = "bank_compliance"

# Attribute names every LogRecord carries; anything else is an ``extra`` field.
_STANDARD_KEYS = frozenset(logging.LogRecord("", 0, "", 0, (), None, None).__dict__)

# Emitted in place of a value that is not in its allow-list or not a UUID.
_INVALID = "invalid"

# Allow-listed event names. Extend as new events are added to the code.
EVENTS = frozenset(
    {
        "api_request",
        "rate_limited",
        "budget_exceeded",
        "provider_error",
        "startup",
        "answer_generated",
        "answer.started",
        "guard_done",
        "grade_done",
        "hello_trace",
        "hello_trace_error",
        "model_busy",
        "model_call",
        "model_retry",
        "ingest_error",
        "ingest_finished",
        "ingest_flagged",
        "ingest_started",
        "node_started",
        "refused",
        "draft_done",
        "approval_done",
        "retrieve_done",
        "retrieve_error",
        "rewrite_done",
        "router_done",
        "tool_answered",
        "tool_error",
    }
)

# Allow-listed node names. Extend as new nodes are added to the code.
NODES = frozenset(
    {
        "api",
        "answer",
        "answer_node",
        "approval",
        "draft",
        "grade",
        "guard",
        "hello_fast",
        "hello_gemini",
        "hello_groq",
        "ingest",
        "llm",
        "refuse",
        "retrieve",
        "rewrite_query",
        "router",
        "tool_agent",
    }
)

# Allow-listed SEC-2 scan pattern ids (app.rag.scan). Extend with scan.py.
PATTERNS = frozenset(
    {
        "disregard_above",
        "ignore_previous",
        "onceki_talimatlari_yok_say",
        "system_prompt",
    }
)

# Allow-listed error codes: exception class names only (``type(exc).__name__``).
# Extend as new error types appear; unknown class names are emitted as invalid.
ERROR_CODES = frozenset(
    {
        "TypeError",
        "AttributeError",
        "KeyError",
        "InvalidAuthorizationSpecification",
        "InvalidPassword",
        "InvalidCatalogName",
        "DatabaseError",
        "InterfaceError",
        "ProgrammingError",
        "OSError",
        "MissingSecretError",
        "OperationalError",
        "ConnectionRefusedError",
        "PoolTimeout",
        "ClientError",
        "ConnectionError",
        "ServerError",
        "ModelBusy",
        "QuotaExhausted",
        "DeadlineExceeded",
        "ExtractionError",
        "GoogleModelNotFoundError",
        "IngestError",
        "ManifestError",
        "ResourceExhausted",
        "RuntimeError",
        "ServiceUnavailable",
        "StoreError",
        "TimeoutError",
        "ValueError",
    }
)

# Shapes for free-form identifier fields (doc_id, chunk_id): identifier-like,
# no spaces, so phone numbers and short secrets cannot pass.
_ID_SHAPE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _sanitize_field(key: str, value: Any) -> Any:
    """Restrict one emitted field to an allow-listed value or a parsed UUID.

    Anything free-form (raw user text, phone numbers, short secrets,
    identifier-shaped strings) fails the set or UUID check and is replaced with
    ``invalid`` rather than sanitized, because sanitizing free text can still
    leak.
    """
    if key == "duration_ms":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        return _INVALID
    if not isinstance(value, str):
        return _INVALID
    if key in ("request_id", "thread_id"):
        try:
            uuid.UUID(value)
        except ValueError:
            return _INVALID
        return value
    if key == "event":
        return value if value in EVENTS else _INVALID
    if key == "node":
        return value if value in NODES else _INVALID
    if key == "pattern":
        return value if value in PATTERNS else _INVALID
    if key in ("doc_id", "chunk_id"):
        return value if _ID_SHAPE.match(value) else _INVALID
    if key == "error":
        return value if value in ERROR_CODES else _INVALID
    return _INVALID


class JsonFormatter(logging.Formatter):
    """Formats a record as one JSON line from the allow-listed fields only."""

    def format(self, record: logging.LogRecord) -> str:
        extras: dict[str, Any] = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_KEYS and not key.startswith("_")
        }
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
        }
        for key in _LOG_FIELDS[2:]:
            if key in extras:
                payload[key] = _sanitize_field(key, extras[key])
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the application logger to write JSON lines to stdout."""
    logger = logging.getLogger(_ROOT_LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    # Third-party loggers that can echo a connection string (and so the DB
    # password) in their messages: psycopg_pool logs "error connecting in
    # 'pool-1': <conninfo error>". Render showed the full Neon URL that way
    # (2026-12-23). Our code logs the error class instead.
    for noisy in (
        "psycopg",
        "psycopg.pool",
        "psycopg_pool",
        "sqlalchemy.engine",
        "sqlalchemy.pool",
    ):
        third_party = logging.getLogger(noisy)
        third_party.setLevel(logging.CRITICAL)
        third_party.propagate = False


def get_logger(name: str = "") -> logging.Logger:
    """Return a child of the application logger."""
    return logging.getLogger(_ROOT_LOGGER_NAME if not name else f"{_ROOT_LOGGER_NAME}.{name}")
