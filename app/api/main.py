"""FastAPI backend for the bank compliance agent (TDD 1.3, 1.4, 7, 8, 11).

Run locally with one worker (TDD 2.1):

    uvicorn app.api.main:app --host 0.0.0.0 --port 8000

Endpoints (TDD section 7):
- ``GET  /health``
- ``POST /threads``
- ``POST /threads/{thread_id}/messages`` (SSE)
- ``POST /threads/{thread_id}/resume`` (SSE)
- ``GET  /threads/{thread_id}``
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Literal, cast

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from langgraph.types import Command
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import app.llm as _llm_module
from app.api.limits import (
    DAILY_BUCKET_THREADS,
    DAILY_BUCKET_TURNS,
    DEFAULT_DAILY_THREAD_BUDGET,
    DEFAULT_DAILY_TURN_BUDGET,
    DEFAULT_GLOBAL_RATE_LIMIT,
    DEFAULT_THREAD_RATE_LIMIT,
    QUOTA_EXHAUSTED_MESSAGE,
    RollingWindowLimiter,
    ThreadLockCapacityError,
    ThreadLockRegistry,
)
from app.api.schemas import (
    HealthResponse,
    MessageRequest,
    ResumeRequest,
    ThreadCreateResponse,
    ThreadMessage,
    ThreadStateResponse,
)
from app.cli import build_deps, detect_language
from app.config import Settings, get_settings
from app.graph.build import build_graph
from app.graph.checkpoint import async_postgres_saver
from app.graph.state import new_turn_input
from app.llm import DailyCounter, ModelBusy, QuotaExhausted
from app.logging import get_logger, setup_logging
from app.mcp_client import McpTools
from app.pii import mask_pii
from app.rag.manifest import ManifestError, load_manifest
from app.tracing import configure_tracing

_logger = get_logger("api")

DbChecker = Callable[[], Awaitable[bool]]

#: Maximum raw HTTP request body size in bytes (enforced while receiving).
MAX_BODY_BYTES = 8 * 1024

_DEFAULT_ALLOWED_ORIGINS = ["http://localhost:5173"]
_CORS_ALLOW_METHODS = "GET, POST, OPTIONS"
_CORS_ALLOW_HEADERS = "Content-Type, X-Request-ID, Accept"
_CORS_EXPOSE_HEADERS = "X-Request-ID"

_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "data" / "sources" / "manifest.yaml"

# Fixed, safe error messages (TDD section 7, SEC-5, SEC-13).
_VALIDATION_ERROR_MESSAGE = "Invalid request."
_PAYLOAD_TOO_LARGE_MESSAGE = "Request body is too large."
_NOT_FOUND_MESSAGE = "Not found."
_METHOD_NOT_ALLOWED_MESSAGE = "Method not allowed."
_INTERNAL_ERROR_MESSAGE = "Internal server error."
_RATE_LIMIT_MESSAGE = "Rate limit exceeded. Please wait before trying again."
_THREAD_RATE_LIMIT_MESSAGE = "Too many threads created. Please wait before trying again."
_BUSY_MESSAGE = "Service is busy, please try again in a minute."
_DB_UNAVAILABLE_MESSAGE = "Service is temporarily unavailable. Please try again shortly."
_UNEXPECTED_STREAM_ERROR_MESSAGE = "An unexpected error occurred. Please try again."
_DISALLOWED_ORIGIN_MESSAGE = "Disallowed CORS origin."

_HTTP_STATUS_MESSAGES: dict[int, str] = {
    status.HTTP_400_BAD_REQUEST: _VALIDATION_ERROR_MESSAGE,
    status.HTTP_404_NOT_FOUND: _NOT_FOUND_MESSAGE,
    status.HTTP_405_METHOD_NOT_ALLOWED: _METHOD_NOT_ALLOWED_MESSAGE,
    status.HTTP_413_CONTENT_TOO_LARGE: _PAYLOAD_TOO_LARGE_MESSAGE,
    status.HTTP_422_UNPROCESSABLE_CONTENT: _VALIDATION_ERROR_MESSAGE,
    status.HTTP_429_TOO_MANY_REQUESTS: _RATE_LIMIT_MESSAGE,
    status.HTTP_500_INTERNAL_SERVER_ERROR: _INTERNAL_ERROR_MESSAGE,
    status.HTTP_503_SERVICE_UNAVAILABLE: _BUSY_MESSAGE,
}

_METHODS_WITH_BODY = frozenset({"POST", "PUT", "PATCH"})

_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

_MESSAGE_ROLE_MAP: dict[str, Literal["human", "ai", "system", "tool"]] = {
    "human": "human",
    "ai": "ai",
    "system": "system",
    "tool": "tool",
}


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame with JSON-encoded data."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _validated_origins(origins: list[str]) -> list[str]:
    """Validate CORS allow-list origins: exact origins only, never ``*`` or ``null``."""
    cleaned: list[str] = []
    for raw in origins:
        origin = raw.strip().rstrip("/")
        if not origin:
            raise ValueError("ALLOWED_ORIGINS must not contain empty entries")
        if origin == "*" or origin.lower() == "null":
            raise ValueError(f"Disallowed CORS origin in ALLOWED_ORIGINS: {origin!r}")
        cleaned.append(origin)
    return cleaned


def _env_allowed_origins() -> list[str]:
    """Best-effort bootstrap origins before lifespan loads full ``Settings``."""
    raw = os.environ.get("ALLOWED_ORIGINS")
    if not raw:
        return list(_DEFAULT_ALLOWED_ORIGINS)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("ALLOWED_ORIGINS must be a JSON list of origin strings") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError("ALLOWED_ORIGINS must be a JSON list of origin strings")
    return _validated_origins(parsed)


def _client_ip(request: Request) -> str:
    """Return the connecting client IP without trusting spoofable forwarding headers."""
    return request.client.host if request.client is not None else "unknown"


def _request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    return rid if isinstance(rid, str) else str(uuid.uuid4())


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def _require_uuid4(thread_id: str) -> str:
    """Validate canonical UUID4 format; reject everything else with 404."""
    try:
        parsed = uuid.UUID(thread_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_NOT_FOUND_MESSAGE,
        ) from None
    if parsed.version != 4 or str(parsed) != thread_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_NOT_FOUND_MESSAGE,
        )
    return thread_id


def _safe_page(value: Any) -> int:
    """Return a non-null integer page number, defaulting to ``0`` when unknown."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _first_non_empty_str(*candidates: Any) -> str:
    for value in candidates:
        if isinstance(value, str) and value:
            return value
    return ""


def _load_manifest_source_urls(path: Path = _MANIFEST_PATH) -> dict[str, str]:
    """Load ``doc_id -> source_url`` from ``manifest.yaml`` if present."""
    if not path.is_file():
        return {}
    try:
        return {entry.doc_id: entry.source_url for entry in load_manifest(path)}
    except (ManifestError, OSError) as exc:
        _logger.warning(
            "manifest source_url map unavailable",
            extra={"event": "startup", "error": type(exc).__name__},
        )
        return {}


def _enrich_citations(
    raw_citations: list[Any],
    chunks_by_id: dict[str, dict[str, Any]],
    source_urls: dict[str, str],
) -> list[dict[str, Any]]:
    """Expand citations into full TDD 7 objects with non-null ``page`` and ``source_url``."""
    enriched: list[dict[str, Any]] = []
    for item in raw_citations:
        if isinstance(item, dict):
            chunk_id = str(item.get("chunk_id") or "")
            chunk = chunks_by_id.get(chunk_id) if chunk_id else None
            doc_id = str(item.get("doc_id") or (chunk.get("doc_id") if chunk else None) or chunk_id)
            raw_meta = item.get("metadata")
            meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            raw_chunk_meta = chunk.get("metadata") if chunk is not None else None
            chunk_meta: dict[str, Any] = raw_chunk_meta if isinstance(raw_chunk_meta, dict) else {}
            raw_page = (
                item.get("page")
                if item.get("page") is not None
                else meta.get("page")
                if meta.get("page") is not None
                else chunk.get("page")
                if chunk is not None and chunk.get("page") is not None
                else chunk_meta.get("page")
            )
            text = str(item.get("text") or (chunk.get("text", "") if chunk is not None else ""))
            source_url = _first_non_empty_str(
                item.get("source_url"),
                meta.get("source_url"),
                chunk.get("source_url") if chunk is not None else None,
                chunk_meta.get("source_url"),
                source_urls.get(doc_id),
            )
            enriched.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "page": _safe_page(raw_page),
                    "text": text,
                    "source_url": source_url,
                }
            )
            continue

        cid = str(item)
        chunk = chunks_by_id.get(cid)
        if chunk is not None:
            doc_id = str(chunk.get("doc_id", cid))
            raw_chunk_meta = chunk.get("metadata")
            chunk_meta = raw_chunk_meta if isinstance(raw_chunk_meta, dict) else {}
            raw_page = (
                chunk.get("page") if chunk.get("page") is not None else chunk_meta.get("page")
            )
            source_url = _first_non_empty_str(
                chunk.get("source_url"),
                chunk_meta.get("source_url"),
                source_urls.get(doc_id),
            )
            enriched.append(
                {
                    "chunk_id": str(chunk.get("chunk_id", cid)),
                    "doc_id": doc_id,
                    "page": _safe_page(raw_page),
                    "text": str(chunk.get("text", "")),
                    "source_url": source_url,
                }
            )
        else:
            enriched.append(
                {
                    "chunk_id": cid,
                    "doc_id": cid,
                    "page": 0,
                    "text": "",
                    "source_url": source_urls.get(cid, ""),
                }
            )
    return enriched


def _extract_interrupt_payload(raw_interrupt: Any) -> dict[str, Any]:
    """Normalize LangGraph's ``__interrupt__`` value into a JSON dict."""
    item = raw_interrupt[0] if isinstance(raw_interrupt, (tuple, list)) and raw_interrupt else None
    value = getattr(item, "value", item if item is not None else raw_interrupt)
    if isinstance(value, dict):
        draft = value.get("draft")
        return {"draft": "" if draft is None else str(draft)}
    return {"draft": "" if value is None else str(value)}


async def _default_db_check(settings: Settings) -> bool:
    """Ping Postgres with a short timeout; never logs DSN or exception message."""
    try:
        import psycopg

        async with await psycopg.AsyncConnection.connect(
            settings.database_url_psycopg, connect_timeout=3
        ) as conn:
            await conn.execute("SELECT 1")
        return True
    except Exception as exc:  # noqa: BLE001 - health endpoint reports db=false
        _logger.error(
            "database health check failed",
            extra={"event": "provider_error", "error": type(exc).__name__},
        )
        return False


async def _send_json_message(
    send: Send,
    status_code: int,
    message: str,
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"message": message}).encode("utf-8")
    response_headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if headers:
        response_headers.extend(headers)
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": response_headers,
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


def _scope_request_id(scope: Scope) -> str:
    """Return a valid UUID4/UUID request id from ASGI scope state, or a new UUID4."""
    state = scope.get("state")
    raw_rid = state.get("request_id") if isinstance(state, dict) else None
    if isinstance(raw_rid, str):
        try:
            uuid.UUID(raw_rid)
            return raw_rid
        except ValueError:
            pass
    return str(uuid.uuid4())


class _SanitizeErrorsMiddleware:
    """Outermost pure-ASGI middleware catching unhandled exceptions before Starlette/Uvicorn.

    Logs only ``type(exc).__name__`` with ``request_id`` and ``node="api"`` via
    ``app.logging`` (never tracebacks or exception text), sends a fixed 500 JSON
    body when the response has not started (or closes the stream cleanly if it
    has), and never re-raises.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        response_started = False
        response_complete = False

        async def _tracking_send(message: Message) -> None:
            nonlocal response_started, response_complete
            msg_type = message["type"]
            if msg_type == "http.response.start":
                response_started = True
            elif msg_type == "http.response.body" and not message.get("more_body", False):
                response_complete = True
            await send(message)

        try:
            await self._app(scope, receive, _tracking_send)
        except Exception as exc:  # noqa: BLE001 - outermost sanitizer must never re-raise
            rid = _scope_request_id(scope)
            _logger.error(
                "unhandled api error",
                extra={
                    "request_id": rid,
                    "node": "api",
                    "event": "provider_error",
                    "error": type(exc).__name__,
                },
            )
            try:
                if not response_started:
                    await _send_json_message(
                        send,
                        status.HTTP_500_INTERNAL_SERVER_ERROR,
                        _INTERNAL_ERROR_MESSAGE,
                        headers=[
                            (b"x-request-id", rid.encode("ascii")),
                            (b"x-content-type-options", b"nosniff"),
                            (b"referrer-policy", b"no-referrer"),
                            (b"x-frame-options", b"DENY"),
                            (b"cache-control", b"no-store"),
                        ],
                    )
                elif not response_complete:
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
            except Exception as send_exc:  # noqa: BLE001 - never re-raise out of sanitizer
                _logger.error(
                    "failed to send sanitized error response",
                    extra={
                        "request_id": rid,
                        "node": "api",
                        "event": "provider_error",
                        "error": type(send_exc).__name__,
                    },
                )


class _BodySizeLimitMiddleware:
    """Pure ASGI middleware capping incoming request bodies before JSON parsing.

    Rejects oversized ``Content-Length`` immediately and stops reading chunked
    or unframed bodies as soon as the byte limit is exceeded.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        headers = scope.get("headers", ())
        content_lengths: list[int] = []
        has_transfer_encoding = False
        for name, value in headers:
            lower = name.lower()
            if lower == b"content-length":
                try:
                    parsed_len = int(value.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    await _send_json_message(
                        send, status.HTTP_400_BAD_REQUEST, _VALIDATION_ERROR_MESSAGE
                    )
                    return
                if parsed_len < 0:
                    await _send_json_message(
                        send, status.HTTP_400_BAD_REQUEST, _VALIDATION_ERROR_MESSAGE
                    )
                    return
                content_lengths.append(parsed_len)
            elif lower == b"transfer-encoding":
                has_transfer_encoding = True

        if len(set(content_lengths)) > 1:
            await _send_json_message(send, status.HTTP_400_BAD_REQUEST, _VALIDATION_ERROR_MESSAGE)
            return
        if content_lengths and content_lengths[0] > self._max_bytes:
            await _send_json_message(
                send, status.HTTP_413_CONTENT_TOO_LARGE, _PAYLOAD_TOO_LARGE_MESSAGE
            )
            return

        method = str(scope.get("method", "GET")).upper()
        should_read_body = (
            method in _METHODS_WITH_BODY
            or has_transfer_encoding
            or bool(content_lengths and content_lengths[0] > 0)
        )
        if not should_read_body:
            await self._app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total = 0
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if chunk:
                total += len(chunk)
                if total > self._max_bytes:
                    await _send_json_message(
                        send, status.HTTP_413_CONTENT_TOO_LARGE, _PAYLOAD_TOO_LARGE_MESSAGE
                    )
                    return
                chunks.append(chunk)
            more_body = bool(message.get("more_body", False))

        buffered = b"".join(chunks)
        sent = False

        async def _replay_receive() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self._app(scope, _replay_receive, send)


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply baseline security headers to API responses (VibeSec A05)."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Cache-Control", "no-store")
        return response


class _StrictCorsMiddleware(BaseHTTPMiddleware):
    """Exact-match CORS allow-list reading ``app.state.allowed_origins`` (SEC-7)."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        origin = request.headers.get("origin")
        if not origin:
            return await call_next(request)

        allowed: list[str] = getattr(request.app.state, "allowed_origins", _DEFAULT_ALLOWED_ORIGINS)
        normalized_origin = origin.rstrip("/")
        is_allowed = (
            normalized_origin != "*"
            and normalized_origin.lower() != "null"
            and normalized_origin in allowed
        )

        is_preflight = (
            request.method == "OPTIONS" and "access-control-request-method" in request.headers
        )
        if is_preflight:
            if not is_allowed:
                return JSONResponse(
                    content={"message": _DISALLOWED_ORIGIN_MESSAGE},
                    status_code=status.HTTP_400_BAD_REQUEST,
                    headers={"Vary": "Origin"},
                )
            return Response(
                status_code=status.HTTP_204_NO_CONTENT,
                headers={
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": _CORS_ALLOW_METHODS,
                    "Access-Control-Allow-Headers": _CORS_ALLOW_HEADERS,
                    "Access-Control-Expose-Headers": _CORS_EXPOSE_HEADERS,
                    "Access-Control-Max-Age": "600",
                    "Vary": "Origin",
                },
            )

        response = await call_next(request)
        response.headers["Vary"] = "Origin"
        if is_allowed:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Expose-Headers"] = _CORS_EXPOSE_HEADERS
        return response


class _RequestIdMiddleware(BaseHTTPMiddleware):
    """Attach a fresh UUID4 ``X-Request-ID`` to every request and log duration."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = str(uuid.uuid4())
        request.state.request_id = rid
        started = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        elapsed_ms = (time.monotonic() - started) * 1000
        _logger.info(
            "http request finished",
            extra={"request_id": rid, "duration_ms": elapsed_ms},
        )
        return response


async def _enforce_turn_limits(request: Request) -> None:
    """Enforce per-IP rate limit, global per-minute cap, and daily budget (SEC-5, SEC-13)."""
    ip = _client_ip(request)
    per_ip: RollingWindowLimiter = request.app.state.per_ip_limiter
    allowed, retry_after = await per_ip.check(ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=_RATE_LIMIT_MESSAGE,
            headers={"Retry-After": str(retry_after)},
        )

    global_limiter: RollingWindowLimiter = request.app.state.global_limiter
    allowed, retry_after = await global_limiter.check("global")
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=QUOTA_EXHAUSTED_MESSAGE,
            headers={"Retry-After": str(retry_after)},
        )

    budget: DailyCounter = request.app.state.daily_budget
    daily_limit: int = request.app.state.daily_turn_budget
    used = await budget.increment(DAILY_BUCKET_TURNS)
    if used > daily_limit:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=QUOTA_EXHAUSTED_MESSAGE,
        )


async def _enforce_thread_limits(request: Request) -> None:
    """Enforce dedicated per-IP and daily caps on thread creation (SEC-13)."""
    ip = _client_ip(request)
    thread_limiter: RollingWindowLimiter = request.app.state.thread_ip_limiter
    allowed, retry_after = await thread_limiter.check(ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=_THREAD_RATE_LIMIT_MESSAGE,
            headers={"Retry-After": str(retry_after)},
        )

    budget: DailyCounter = request.app.state.daily_budget
    daily_limit: int = request.app.state.daily_thread_budget
    used = await budget.increment(DAILY_BUCKET_THREADS)
    if used > daily_limit:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=QUOTA_EXHAUSTED_MESSAGE,
        )


async def _stream_graph_events(
    graph: Any,
    graph_input: Any,
    *,
    thread_id: str,
    request_id: str,
    thread_locks: ThreadLockRegistry,
    source_urls: dict[str, str],
) -> AsyncIterator[str]:
    """Run ``graph.astream`` and yield SSE frames honoring TDD 1.3 streaming rules.

    Answer text is buffered until ``grade`` returns ``supported``. Drafts are
    only emitted via the ``interrupt`` event. Refusal, tool, and approval
    results have no downstream grader and are emitted when those nodes finish.
    Operations targeting the same ``thread_id`` are serialized via
    ``thread_locks``.
    """
    config: dict[str, Any] = {
        "configurable": {
            "thread_id": thread_id,
            "request_id": request_id,
        }
    }
    started = time.monotonic()
    chunks_by_id: dict[str, dict[str, Any]] = {}
    pending_answer: str | None = None
    pending_citations: list[Any] = []
    emitted_answer = False
    emitted_interrupt = False

    try:
        async with thread_locks.acquire(thread_id):
            async for update in graph.astream(graph_input, config=config, stream_mode="updates"):
                if not isinstance(update, dict):
                    continue
                if "__interrupt__" in update:
                    yield format_sse(
                        "interrupt", _extract_interrupt_payload(update["__interrupt__"])
                    )
                    emitted_interrupt = True
                    continue

                for node_name, node_output in update.items():
                    yield format_sse("progress", {"node": str(node_name)})
                    if not isinstance(node_output, dict):
                        continue

                    raw_chunks = node_output.get("chunks")
                    if isinstance(raw_chunks, list):
                        for chunk in raw_chunks:
                            if isinstance(chunk, dict) and chunk.get("chunk_id"):
                                chunks_by_id[str(chunk["chunk_id"])] = chunk

                    if node_name == "rewrite_query":
                        pending_answer = None
                        pending_citations = []
                    elif node_name == "answer":
                        raw_answer = node_output.get("answer")
                        if raw_answer is not None:
                            pending_answer = str(raw_answer)
                            raw_cites = node_output.get("citations")
                            pending_citations = raw_cites if isinstance(raw_cites, list) else []
                    elif node_name == "draft":
                        # Drafts are only sent inside the ``interrupt`` event (TDD 1.3).
                        pending_answer = None
                        pending_citations = []
                    elif node_name == "grade":
                        grade_value = node_output.get("grade")
                        if (
                            grade_value == "supported"
                            and pending_answer is not None
                            and not emitted_interrupt
                        ):
                            yield format_sse(
                                "answer",
                                {
                                    "text": pending_answer,
                                    "citations": _enrich_citations(
                                        pending_citations, chunks_by_id, source_urls
                                    ),
                                },
                            )
                            emitted_answer = True
                        pending_answer = None
                        pending_citations = []
                    elif node_name in ("refuse", "tool_agent", "approval"):
                        raw_final = node_output.get("answer")
                        if raw_final is not None:
                            raw_cites = node_output.get("citations")
                            cites_list = raw_cites if isinstance(raw_cites, list) else []
                            yield format_sse(
                                "answer",
                                {
                                    "text": str(raw_final),
                                    "citations": _enrich_citations(
                                        cites_list, chunks_by_id, source_urls
                                    ),
                                },
                            )
                            emitted_answer = True
                            pending_answer = None
                            pending_citations = []

        if not emitted_answer and not emitted_interrupt:
            # Never emit ungraded buffered answer text (TDD 1.3).
            _ = pending_answer
        yield format_sse("done", {})
    except (ModelBusy, ThreadLockCapacityError) as exc:
        _logger.warning(
            "graph run hit busy condition",
            extra={
                "request_id": request_id,
                "thread_id": thread_id,
                "event": "model_busy",
                "error": type(exc).__name__,
                "duration_ms": (time.monotonic() - started) * 1000,
            },
        )
        yield format_sse("error", {"message": _BUSY_MESSAGE})
    except QuotaExhausted as exc:
        _logger.warning(
            "graph run hit daily quota",
            extra={
                "request_id": request_id,
                "thread_id": thread_id,
                "event": "provider_error",
                "error": type(exc).__name__,
                "duration_ms": (time.monotonic() - started) * 1000,
            },
        )
        yield format_sse("error", {"message": QUOTA_EXHAUSTED_MESSAGE})
    except Exception as exc:  # noqa: BLE001 - SSE stream reports safe error without echoing text
        _logger.error(
            "graph stream failed",
            extra={
                "request_id": request_id,
                "thread_id": thread_id,
                "event": "provider_error",
                "error": type(exc).__name__,
                "duration_ms": (time.monotonic() - started) * 1000,
            },
        )
        yield format_sse("error", {"message": _UNEXPECTED_STREAM_ERROR_MESSAGE})


def _build_default_daily_budget(settings: Settings) -> tuple[DailyCounter, Any]:
    """Build the default Postgres-backed daily counter with a lazy pool."""
    from psycopg_pool import AsyncConnectionPool

    def make_pool() -> Any:
        return AsyncConnectionPool(
            settings.database_url_psycopg,
            min_size=1,
            max_size=2,
            open=False,
            timeout=30.0,
        )

    # The factory lets the counter replace a pool whose open failed (a Neon
    # cold start); shutdown closes whatever pool the counter holds then.
    counter = _llm_module.PgDailyCounter(make_pool(), make_pool)
    return counter, counter


def _configure_app_state(
    app_instance: FastAPI,
    *,
    settings: Settings,
    graph: Any,
    db_checker: DbChecker | None,
    global_rate_limit: str,
    daily_turn_budget: int,
    thread_rate_limit: str,
    daily_thread_budget: int,
    daily_budget: DailyCounter | None,
    source_urls: dict[str, str] | None,
) -> None:
    app_instance.state.settings = settings
    app_instance.state.allowed_origins = _validated_origins(settings.allowed_origins)
    app_instance.state.graph = graph
    app_instance.state.db_checker = db_checker or (lambda: _default_db_check(settings))
    app_instance.state.per_ip_limiter = RollingWindowLimiter.from_spec(settings.rate_limit)
    app_instance.state.global_limiter = RollingWindowLimiter.from_spec(global_rate_limit)
    app_instance.state.thread_ip_limiter = RollingWindowLimiter.from_spec(thread_rate_limit)
    app_instance.state.daily_turn_budget = daily_turn_budget
    app_instance.state.daily_thread_budget = daily_thread_budget
    app_instance.state.thread_locks = ThreadLockRegistry()
    app_instance.state.source_urls = (
        dict(source_urls) if source_urls is not None else _load_manifest_source_urls()
    )
    if daily_budget is not None:
        app_instance.state.daily_budget = daily_budget
        app_instance.state.daily_budget_pool = None
    else:
        counter, pool = _build_default_daily_budget(settings)
        app_instance.state.daily_budget = counter
        app_instance.state.daily_budget_pool = pool


async def _close_owned_resources(instance: FastAPI) -> None:
    """Close owned lifespan resources in order: McpTools, saver, budget pool."""
    mcp: McpTools | None = getattr(instance.state, "mcp", None)
    instance.state.mcp = None
    if mcp is not None:
        try:
            await mcp.close()
        except Exception as exc:  # noqa: BLE001 - cleanup must continue
            _logger.error(
                "mcp shutdown failed",
                extra={"node": "api", "event": "provider_error", "error": type(exc).__name__},
            )

    saver_stack: AsyncExitStack | None = getattr(instance.state, "saver_stack", None)
    instance.state.saver_stack = None
    if saver_stack is not None:
        try:
            await saver_stack.aclose()
        except Exception as exc:  # noqa: BLE001 - cleanup must continue
            _logger.error(
                "checkpointer shutdown failed",
                extra={"node": "api", "event": "provider_error", "error": type(exc).__name__},
            )

    pool = getattr(instance.state, "daily_budget_pool", None)
    if pool is not None:
        try:
            await pool.close()
        except Exception as exc:  # noqa: BLE001 - cleanup must continue
            _logger.error(
                "daily budget pool shutdown failed",
                extra={"node": "api", "event": "provider_error", "error": type(exc).__name__},
            )


def _require_graph(request: Request) -> Any:
    """Return the compiled graph, or 503 if the DB was unavailable at startup."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_DB_UNAVAILABLE_MESSAGE,
        )
    return graph


def create_app(
    *,
    settings: Settings | None = None,
    graph: Any = None,
    checkpointer: Any = None,
    db_checker: DbChecker | None = None,
    global_rate_limit: str = DEFAULT_GLOBAL_RATE_LIMIT,
    daily_turn_budget: int = DEFAULT_DAILY_TURN_BUDGET,
    thread_rate_limit: str = DEFAULT_THREAD_RATE_LIMIT,
    daily_thread_budget: int = DEFAULT_DAILY_THREAD_BUDGET,
    daily_budget: DailyCounter | None = None,
    source_urls: dict[str, str] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    When called with no arguments (production), settings, tracing, the lazy
    :class:`app.mcp_client.McpTools`, the Postgres checkpointer
    (:func:`app.graph.checkpoint.async_postgres_saver`), dependencies, and
    the compiled graph are initialized inside the FastAPI lifespan. If the
    database is unreachable at startup, the app stays up serving ``/health``
    (``200``, ``db: false``) and returns ``503 {"message"}`` on thread
    endpoints.

    Tests may inject ``settings``, ``graph``, ``checkpointer``,
    ``db_checker``, ``daily_budget`` (e.g. ``MemoryDailyCounter``), and
    ``source_urls`` so they run without ``.env``, Postgres, or live model
    calls.
    """

    @asynccontextmanager
    async def lifespan(instance: FastAPI) -> AsyncIterator[None]:
        if getattr(instance.state, "graph", None) is None:
            setup_logging()
            loaded_settings = settings or get_settings()
            configure_tracing(loaded_settings)
            mcp = McpTools()
            instance.state.mcp = mcp
            saver_stack = AsyncExitStack()
            instance.state.saver_stack = saver_stack
            built_graph: Any = None
            db_available = True
            try:
                active_checkpointer = (
                    checkpointer
                    if checkpointer is not None
                    else await saver_stack.enter_async_context(
                        async_postgres_saver(loaded_settings.database_url_psycopg)
                    )
                )
                deps = build_deps(loaded_settings, mcp=mcp)
                built_graph = build_graph(deps, checkpointer=active_checkpointer)
            except Exception as exc:  # noqa: BLE001 - degrade gracefully if DB is unreachable
                db_available = False
                _logger.error(
                    "graph startup failed; serving degraded health only",
                    extra={
                        "node": "api",
                        "event": "provider_error",
                        "error": type(exc).__name__,
                    },
                )
                await _close_owned_resources(instance)
            _configure_app_state(
                instance,
                settings=loaded_settings,
                graph=built_graph,
                db_checker=db_checker,
                global_rate_limit=global_rate_limit,
                daily_turn_budget=daily_turn_budget,
                thread_rate_limit=thread_rate_limit,
                daily_thread_budget=daily_thread_budget,
                daily_budget=daily_budget,
                source_urls=source_urls,
            )
            if db_available:
                _logger.info("api started", extra={"event": "startup"})
        try:
            yield
        finally:
            await _close_owned_resources(instance)

    api = FastAPI(
        title="Bank Compliance Agent API",
        version="0.1.0",
        lifespan=lifespan,
    )

    if settings is not None and graph is not None:
        _configure_app_state(
            api,
            settings=settings,
            graph=graph,
            db_checker=db_checker,
            global_rate_limit=global_rate_limit,
            daily_turn_budget=daily_turn_budget,
            thread_rate_limit=thread_rate_limit,
            daily_thread_budget=daily_thread_budget,
            daily_budget=daily_budget,
            source_urls=source_urls,
        )
    else:
        api.state.allowed_origins = _validated_origins(
            settings.allowed_origins if settings is not None else _env_allowed_origins()
        )
        if settings is not None:
            api.state.settings = settings
        if db_checker is not None:
            api.state.db_checker = db_checker

    # Middleware order: added last = outermost. SanitizeErrors wraps RequestId,
    # CORS, security headers, body-size limits, and routes so unhandled
    # exceptions never reach Starlette's ServerErrorMiddleware or Uvicorn.
    api.add_middleware(_BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)
    api.add_middleware(_SecurityHeadersMiddleware)
    api.add_middleware(_StrictCorsMiddleware)
    api.add_middleware(_RequestIdMiddleware)
    api.add_middleware(_SanitizeErrorsMiddleware)

    @api.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Never echo ``loc``, ``input``, or ``ctx`` so raw user text/PII cannot leak in 422s.
        _ = (request, exc)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"message": _VALIDATION_ERROR_MESSAGE},
        )

    @api.exception_handler(StarletteHTTPException)
    async def _http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        _ = request
        message = (
            exc.detail
            if isinstance(exc, HTTPException) and isinstance(exc.detail, str) and exc.detail
            else _HTTP_STATUS_MESSAGES.get(exc.status_code, _INTERNAL_ERROR_MESSAGE)
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"message": message},
            headers=exc.headers,
        )

    @api.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        _logger.error(
            "unhandled api error",
            extra={
                "request_id": _request_id(request),
                "node": "api",
                "event": "provider_error",
                "error": type(exc).__name__,
            },
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"message": _INTERNAL_ERROR_MESSAGE},
        )

    @api.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        checker = cast(DbChecker, request.app.state.db_checker)
        graph_ready = getattr(request.app.state, "graph", None) is not None
        try:
            db_ok = bool(await checker()) and graph_ready
        except Exception as exc:  # noqa: BLE001 - liveness stays 200 and reports db=false
            _logger.error(
                "database health check failed",
                extra={"event": "provider_error", "error": type(exc).__name__},
            )
            db_ok = False
        return HealthResponse(status="ok", db=db_ok)

    @api.post("/threads", response_model=ThreadCreateResponse)
    async def create_thread(request: Request) -> ThreadCreateResponse:
        _require_graph(request)
        await _enforce_thread_limits(request)
        return ThreadCreateResponse(thread_id=str(uuid.uuid4()))

    @api.post("/threads/{thread_id}/messages")
    async def post_message(
        body: MessageRequest,
        request: Request,
        thread_id: str = Depends(_require_uuid4),
    ) -> StreamingResponse:
        graph = _require_graph(request)
        await _enforce_turn_limits(request)
        masked = mask_pii(body.text)
        language = body.language or detect_language(masked)
        turn_input = new_turn_input(masked, language)
        return StreamingResponse(
            _stream_graph_events(
                graph,
                turn_input,
                thread_id=thread_id,
                request_id=_request_id(request),
                thread_locks=request.app.state.thread_locks,
                source_urls=request.app.state.source_urls,
            ),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @api.post("/threads/{thread_id}/resume")
    async def resume_thread(
        body: ResumeRequest,
        request: Request,
        thread_id: str = Depends(_require_uuid4),
    ) -> StreamingResponse:
        graph = _require_graph(request)
        await _enforce_turn_limits(request)
        resume_payload: dict[str, Any] = {"action": body.action}
        if body.action == "edit" and body.text is not None:
            resume_payload["text"] = mask_pii(body.text)
        return StreamingResponse(
            _stream_graph_events(
                graph,
                Command(resume=resume_payload),
                thread_id=thread_id,
                request_id=_request_id(request),
                thread_locks=request.app.state.thread_locks,
                source_urls=request.app.state.source_urls,
            ),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @api.get("/threads/{thread_id}", response_model=ThreadStateResponse)
    async def get_thread(
        request: Request,
        thread_id: str = Depends(_require_uuid4),
    ) -> ThreadStateResponse:
        graph = _require_graph(request)
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        values: dict[str, Any] = {}
        raw_tasks: Any = ()
        if snapshot is not None:
            maybe_values = getattr(snapshot, "values", None)
            if isinstance(maybe_values, dict):
                values = maybe_values
            raw_tasks = getattr(snapshot, "tasks", ()) or ()

        messages: list[ThreadMessage] = []
        raw_messages = values.get("messages")
        if isinstance(raw_messages, list):
            for msg in raw_messages:
                msg_type = getattr(msg, "type", None)
                if msg_type is None and isinstance(msg, dict):
                    msg_type = msg.get("role") or msg.get("type")
                role = _MESSAGE_ROLE_MAP.get(str(msg_type), "ai")
                content = (
                    _extract_text(msg.get("content", ""))
                    if isinstance(msg, dict)
                    else _extract_text(getattr(msg, "content", ""))
                )
                messages.append(ThreadMessage(role=role, content=content))

        pending_interrupt: dict[str, Any] | None = None
        for task in raw_tasks:
            interrupts = getattr(task, "interrupts", ()) or ()
            if interrupts:
                pending_interrupt = _extract_interrupt_payload(interrupts)
                break

        return ThreadStateResponse(
            thread_id=thread_id,
            messages=messages,
            pending_interrupt=pending_interrupt,
        )

    return api


app = create_app()
