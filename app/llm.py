"""The only way to call a model (TDD 2.1, M2 Part A).

Every model call goes through :class:`Llm`: an in-memory RPM limiter and a
token-per-minute bucket fed from reported usage, a daily request counter in
Postgres, a 60 s wall-clock timeout that cancels the request, SDK retries
off, and at most 2 attempts on a 429 or timeout with backoff. After that the
caller gets ``ModelBusy``. At the daily cap the caller gets
``QuotaExhausted``.

The default daily counter is :class:`PgDailyCounter`, so the cap survives a
restart; :class:`MemoryDailyCounter` is for explicit test injection.
Embeddings go through the same wrapper: inputs are split into provider
batches under both the item-count and the 20,000-token limits and every
batch passes the limiters and the cap on its own, so one embedding call
can never slip past the free tier unnoticed. Documents use the
``RETRIEVAL_DOCUMENT`` task type, queries ``RETRIEVAL_QUERY``.

Model ids and provider choice come from ``app/config.py``; nothing is
hard-coded here beyond the free-tier token caps.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import time
import uuid
from collections import deque
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, Literal, Protocol, cast
from zoneinfo import ZoneInfo

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, SecretStr

from app.config import Settings
from app.logging import get_logger

#: Hard wall-clock timeout for one provider call; ``asyncio.wait_for``
#: cancels the request itself (M2 requirement in docs/LOG.md).
CALL_TIMEOUT_SECONDS = (
    25.0  # was 60: a hung free-tier call left the UI on 'Working on it' ~2.5 min (2026-12-24)
)
#: At most 2 attempts on a 429 or a timeout (one initial call plus one
#: retry); each attempt passes through the limiters again.
MAX_RETRIES = 1
#: Texts per embedding provider request. The provider takes at most 100
#: texts per ``embed_content`` request (langchain-google-genai's
#: ``_DEFAULT_BATCH_SIZE``); the wrapper splits bigger inputs itself so each
#: provider request gets its own limiter pass, quota reservation and usage
#: record.
EMBED_BATCH_SIZE = 100
#: Tokens per embedding provider request (langchain-google-genai's
#: ``_MAX_TOKENS_PER_BATCH``). Batches are split so no request exceeds it;
#: each text's token count is estimated as its UTF-8 byte length, a true
#: upper bound because a token is never shorter than one byte (round-3
#: review finding, docs/LOG.md). A single text over the limit raises
#: ``ValueError`` before any provider call.
EMBED_BATCH_TOKENS = 12_000  # under EMBED_TPM so one batch never fills a whole minute

# The installed SDK's embedding task types: documents use
# RETRIEVAL_DOCUMENT, queries RETRIEVAL_QUERY (embeddings.py:424, :490).
_TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
_TASK_QUERY = "RETRIEVAL_QUERY"

# Token-per-minute buckets, 20% under the free-tier limits (250K chat, 30K
# embeddings, checked 2026-12-22; docs/LOG.md). RPM and the daily caps are
# settings; the TPM buckets are constants because the limits are per model.
CHAT_TPM = 200_000
EMBED_TPM = 15_000  # half the 30K free TPM; see docs/LOG.md (Neon ingest 429)

Role = Literal["smart", "fast", "judge"]

_logger = get_logger("llm")


class ModelBusy(Exception):
    """A 429 or timeout survived all retries: "busy, try again in a minute"."""


class QuotaExhausted(Exception):
    """The daily request cap for this model is used up."""


def _is_retryable(exc: BaseException) -> bool:
    """A 429, a 503 "high demand" or a timeout is retryable (503s took out 8 of
    43 items in the final-merged eval run, 2026-12-23)."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__
    if name in ("ResourceExhausted", "RateLimitError"):
        return True
    if getattr(exc, "code", None) in (429, 503):  # ClientError 429 / ServerError 503
        return True
    if name in ("ServiceUnavailable", "GoogleAPIError") and "503" in str(exc):
        return True
    return "429" in str(exc)


_QUOTA_TZ = ZoneInfo("America/Los_Angeles")


def _quota_day() -> date:
    """The provider's quota day. Gemini free-tier daily limits reset at
    midnight Pacific time, not UTC: a UTC day let the counter "reset" while
    Google still counted the old day, so a full eval run hit real 429s
    (found in the M4 `final` run, 2026-12-23)."""
    return datetime.now(_QUOTA_TZ).date()


def _validated_request_id(request_id: str | None) -> str | None:
    """Keep only UUID-shaped request ids.

    ``app.logging`` emits ``request_id`` only when it parses as a UUID, so
    anything else is dropped here instead of reaching the log line as
    ``invalid``.
    """
    if request_id is None:
        return None
    try:
        uuid.UUID(request_id)
    except ValueError:
        return None
    return request_id


# The limiter entry of the call running in this task. ``_run`` sets it after
# ``acquire``; usage recording reads it, so concurrent calls never correct each
# other's entries (asyncio tasks each get their own context copy).
_CURRENT_ENTRY: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar(
    "_CURRENT_ENTRY", default=None
)


class InMemoryRateLimiter:
    """Rolling 60-second window for both requests and tokens.

    Every call is an entry ``[time, tokens]``. ``acquire(estimate)`` waits until
    the entries still inside the window leave room for one more request and
    ``estimate`` more tokens, then adds the entry. ``record_usage`` corrects the
    newest entry to the reported usage. A rolling window bounds the tokens in
    *any* 60 s span, which a refilling bucket did not (Codex, live-run review).
    One process only (owner decision 2026-12-22): one ``asyncio.Lock``.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        *,
        window_seconds: float = 60.0,
    ) -> None:
        self._rpm = rpm
        self._tpm = tpm
        self._window = window_seconds
        self._entries: deque[list[float]] = deque()
        self._lock = asyncio.Lock()

    def _expire(self, now: float) -> None:
        while self._entries and now - self._entries[0][0] >= self._window:
            self._entries.popleft()

    async def acquire(self, tokens: int = 1) -> list[float]:
        """Wait for room for one request and ``tokens`` tokens; return the entry."""
        need = float(min(max(tokens, 1), self._tpm))
        async with self._lock:
            while True:
                now = time.monotonic()
                self._expire(now)
                used = sum(entry[1] for entry in self._entries)
                if len(self._entries) < self._rpm and used + need <= self._tpm:
                    entry = [now, need]
                    self._entries.append(entry)
                    return entry
                # Sleep until the oldest entry leaves the window, capped at 1 s.
                wait = self._entries[0][0] + self._window - now if self._entries else 0.0
                await asyncio.sleep(min(max(wait, 0.001), 1.0))

    def used_tokens(self) -> float:
        """Tokens counted inside the current window."""
        self._expire(time.monotonic())
        return sum(entry[1] for entry in self._entries)

    def record_usage(
        self, tokens: int, reserved: int = 0, entry: list[float] | None = None
    ) -> None:
        """Set this call's entry to the reported usage.

        ``entry`` defaults to the current task's entry (set by ``Llm._run``).
        An entry that already left the window is not counted any more, so it
        is left alone; nothing else is ever changed.
        """
        del reserved
        target = entry if entry is not None else _CURRENT_ENTRY.get()
        if target is not None and any(e is target for e in self._entries):
            target[1] = float(tokens)


class DailyCounter(Protocol):
    """One row per model per quota day (Pacific time).

    ``increment`` returns the new count after adding *n*. ``try_reserve``
    adds *n* only while the result stays at or below *cap* and returns the
    new count; otherwise it changes nothing and returns ``None`` (Codex
    finding: a rejected batch must not push the counter past the cap and
    block smaller requests that would still fit).
    """

    async def increment(self, model: str, n: int = 1) -> int: ...

    async def try_reserve(self, model: str, n: int, cap: int) -> int | None: ...


class MemoryDailyCounter:
    """In-memory daily counter, for explicit test injection only.

    The cap is lost on restart, which is why production uses
    :class:`PgDailyCounter` (review finding, docs/LOG.md).
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, date], int] = {}

    async def increment(self, model: str, n: int = 1) -> int:
        key = (model, _quota_day())
        count = self._counts.get(key, 0) + n
        self._counts[key] = count
        return count

    async def try_reserve(self, model: str, n: int, cap: int) -> int | None:
        key = (model, _quota_day())
        count = self._counts.get(key, 0)
        if count + n > cap:
            return None
        self._counts[key] = count + n
        return count + n


class PgDailyCounter:
    """Daily counter in Postgres: one row per model per quota day (Pacific time).

    ``pool`` is a ``psycopg_pool.AsyncConnectionPool`` (anything with an
    async ``connection()`` context manager whose connection supports
    ``execute`` and whose cursor supports ``fetchone``). A pool built with
    ``open=False`` is opened lazily on the first increment, so constructing
    the counter never connects or blocks. The table:

    ``quota_daily(model text, day date, requests int, primary key(model, day))``
    """

    _SQL = (
        "INSERT INTO quota_daily (model, day, requests) VALUES (%s, %s, %s) "
        "ON CONFLICT (model, day) "
        "DO UPDATE SET requests = quota_daily.requests + EXCLUDED.requests "
        "RETURNING requests"
    )

    # Atomic check-then-add (Codex finding): the insert path only fires when
    # *n* alone fits under the cap; the conflict path re-checks the summed
    # count under the row lock. No row returned means the reservation did not
    # fit and nothing changed.
    _TRY_SQL = (
        "INSERT INTO quota_daily (model, day, requests) "
        "SELECT %s, %s, %s WHERE %s <= %s "
        "ON CONFLICT (model, day) "
        "DO UPDATE SET requests = quota_daily.requests + EXCLUDED.requests "
        "WHERE quota_daily.requests + EXCLUDED.requests <= %s "
        "RETURNING requests"
    )

    # Existing databases (a Docker volume made before M2, or Neon) never run
    # db/init.sql again, so the counter creates its own table on first use.
    _CREATE = (
        "CREATE TABLE IF NOT EXISTS quota_daily ("
        "model text NOT NULL, day date NOT NULL, requests int NOT NULL, "
        "PRIMARY KEY (model, day))"
    )

    def __init__(self, pool: Any, pool_factory: Any = None) -> None:
        self._pool = pool
        # Builds a fresh pool: a psycopg pool whose open() failed (Neon cold
        # start > timeout) is closed for good, so it must be replaced, not
        # reopened (final-merged-v2 eval: 43/43 errors, 2026-12-24).
        self._pool_factory = pool_factory
        self._ready = False
        self._init_lock = asyncio.Lock()
        self._open_lock = asyncio.Lock()
        self._usable = False

    async def _ensure_open(self) -> None:
        """Open the pool once, under one lock; replace it if opening failed.

        ``_usable`` (not ``pool.closed``) is the readiness flag: psycopg flips
        ``closed`` to False before ``open(wait=True)`` finishes, so concurrent
        callers wait on the lock until the open has really succeeded.
        """
        if self._usable:
            return
        async with self._open_lock:
            if self._usable:
                return
            if getattr(self._pool, "_opened", False) and self._pool_factory is not None:
                self._pool = self._pool_factory()  # a used pool can't reopen
            try:
                await self._pool.open(wait=True, timeout=30.0)
            except BaseException:
                failed = self._pool
                with contextlib.suppress(Exception):
                    await failed.close()
                if self._pool_factory is not None:
                    self._pool = self._pool_factory()  # next call starts clean
                raise
            self._usable = True

    async def close(self) -> None:
        """Close the current pool (including a replacement)."""
        async with self._open_lock:
            self._usable = False
            with contextlib.suppress(Exception):
                await self._pool.close()

    async def _ensure_table(self) -> None:
        """Create the table once, committed, before any increment uses it."""
        if self._ready:
            return
        async with self._init_lock:
            if self._ready:
                return
            async with self._pool.connection() as conn:
                await conn.execute(self._CREATE)
                await conn.commit()
            # Only after the commit: a failed or rolled-back create leaves
            # _ready False, so the next call tries again.
            self._ready = True

    async def increment(self, model: str, n: int = 1) -> int:
        await self._ensure_open()
        await self._ensure_table()
        async with self._pool.connection() as conn:
            cursor = await conn.execute(self._SQL, (model, _quota_day(), n))
            row = await cursor.fetchone()
        if row is None:  # pragma: no cover - upsert always returns a row
            raise RuntimeError("quota_daily upsert returned no row")
        return int(row[0])

    async def try_reserve(self, model: str, n: int, cap: int) -> int | None:
        await self._ensure_open()
        await self._ensure_table()
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                self._TRY_SQL,
                (model, _quota_day(), n, n, cap, cap),
            )
            row = await cursor.fetchone()
        if row is None:  # the reservation did not fit: nothing changed
            return None
        return int(row[0])


def _model_id(role: Role, settings: Settings) -> str:
    return {
        "smart": settings.model_smart,
        "fast": settings.model_fast,
        "judge": settings.model_judge,
    }[role]


def chat_model(role: Role, settings: Settings, tools: Sequence[Any] | None = None) -> Any:
    """Build the chat model for a role. ``FAST_PROVIDER`` picks the fast one.

    SDK retries are off; the wrapper retries instead. The installed
    google-genai SDK turns ``max_retries=0`` into ``1``, so ``1`` is
    passed explicitly for one attempt and no retries.

    ``tools`` (M3 Part A) binds tool schemas so a ``create_agent`` loop
    running through :meth:`Llm.ainvoke` still reaches the provider with
    them; the bound model is only valid for plain calls without a schema.
    """
    model = _build_chat_model(role, settings)
    if tools is not None:
        model = model.bind_tools(tools)
    return model


def _build_chat_model(role: Role, settings: Settings) -> Any:
    if role == "fast" and settings.fast_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.model_fast,
            temperature=0,
            max_retries=0,
            api_key=SecretStr(settings.groq_api_key),
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=_model_id(role, settings),
        temperature=0.2 if role == "smart" else 0,
        # TDD 2.1: SDK retries off. The installed google-genai SDK turns
        # max_retries=0 into 1, so 1 is passed explicitly: one attempt,
        # no retries (verified in M0, see scripts/hello_trace.py).
        max_retries=1,
        google_api_key=settings.google_api_key,
    )


def embeddings(settings: Settings) -> Any:
    """Build the embeddings model (768 dims, TDD 2.1).

    ``GoogleGenerativeAIEmbeddings`` has no ``max_retries`` field; the
    wrapper's timeout and retry cap still apply to every call (see report).
    """
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    kwargs: dict[str, Any] = {
        "model": settings.embed_model,
        "output_dimensionality": settings.embed_dimensions,
        "google_api_key": settings.google_api_key,
    }
    return cast(Any, GoogleGenerativeAIEmbeddings)(**kwargs)


def _default_pool(settings: Settings) -> Any:
    """The production pool behind the default :class:`PgDailyCounter`.

    Built unopened; :class:`PgDailyCounter` opens it on first use, so
    constructing an :class:`Llm` never connects.
    """
    from psycopg_pool import AsyncConnectionPool

    return AsyncConnectionPool(
        settings.database_url, min_size=1, max_size=2, open=False, timeout=30.0
    )


def _estimated_tokens(text: str) -> int:
    """Upper bound of a text's token count: its UTF-8 byte length.

    A token is never shorter than one byte, so the byte length is a true
    upper bound (round-3 review finding: bytes / 3 undercounts
    punctuation-heavy text and batches could exceed the provider limit).
    """
    return len(text.encode("utf-8"))


def _split_embed_batches(texts: list[str]) -> list[list[str]]:
    """Split texts into provider batches under both provider limits.

    The provider takes at most ``EMBED_BATCH_SIZE`` texts and
    ``EMBED_BATCH_TOKENS`` tokens per ``embed_content`` request. Token
    counts are estimated as each text's UTF-8 byte length; a batch is
    flushed when adding the next text would exceed either limit. A single
    text that alone exceeds the token limit raises ``ValueError`` before
    any provider call: it cannot be split further and would fail anyway.
    """
    for text in texts:
        estimate = _estimated_tokens(text)
        if estimate > EMBED_BATCH_TOKENS:
            raise ValueError(
                f"text of {estimate} bytes exceeds the {EMBED_BATCH_TOKENS}-byte "
                "embedding batch limit and cannot be split"
            )
    batches: list[list[str]] = []
    batch: list[str] = []
    tokens = 0
    for text in texts:
        estimate = _estimated_tokens(text)
        if batch and (len(batch) >= EMBED_BATCH_SIZE or tokens + estimate > EMBED_BATCH_TOKENS):
            batches.append(batch)
            batch, tokens = [], 0
        batch.append(text)
        tokens += estimate
    if batch:
        batches.append(batch)
    return batches


class Llm:
    """The single call wrapper: limiters, daily cap, timeout, retries."""

    def __init__(
        self,
        settings: Settings,
        *,
        daily_counter: DailyCounter | None = None,
        model_factory: Any = None,
        backoff_base: float = 30.0,
        call_timeout: float = CALL_TIMEOUT_SECONDS,
    ) -> None:
        self._settings = settings
        # Production default: the cap lives in Postgres and survives a
        # restart. Tests inject MemoryDailyCounter explicitly.
        self._counter: DailyCounter = (
            daily_counter
            if daily_counter is not None
            else PgDailyCounter(_default_pool(settings), lambda: _default_pool(settings))
        )
        self._factory = model_factory
        self._backoff_base = backoff_base
        self._call_timeout = call_timeout
        self._limiters: dict[str, InMemoryRateLimiter] = {}

    def _limiter(self, model_id: str) -> InMemoryRateLimiter:
        """One limiter per model id; RPM and TPM from settings and constants."""
        if model_id not in self._limiters:
            if model_id == self._settings.embed_model:
                rpm, tpm = self._settings.rpm_embed, EMBED_TPM
            elif self._settings.fast_provider == "groq" and model_id == self._settings.model_fast:
                rpm, tpm = self._settings.rpm_groq, CHAT_TPM
            else:
                rpm, tpm = self._settings.rpm_gemini, CHAT_TPM
            self._limiters[model_id] = InMemoryRateLimiter(rpm, tpm)
        return self._limiters[model_id]

    def _cap(self, model_id: str) -> int:
        return (
            self._settings.daily_cap_embed
            if model_id == self._settings.embed_model
            else self._settings.daily_cap
        )

    async def _reserve(self, model_id: str, units: int = 1) -> None:
        """Pass the daily counter; raise QuotaExhausted at the cap.

        ``units`` is how many provider requests the call counts as: Gemini
        counts every text in an embedding batch as one request toward the
        1,000/day embed limit (429 on the Neon ingest, 2026-12-23). The
        reservation is all-or-nothing (Codex finding): a batch that does not
        fit leaves the counter untouched, so a smaller request still fits.
        """
        cap = self._cap(model_id)
        if await self._counter.try_reserve(model_id, units, cap) is None:
            raise QuotaExhausted(f"{model_id}: daily cap {cap} used up")

    def _record_usage(self, model_id: str, result: Any) -> None:
        """Feed a finished chat call's reported usage into its token bucket."""
        usage = getattr(result, "usage_metadata", None)
        if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int):
            self._limiter(model_id).record_usage(usage["total_tokens"])

    async def ainvoke(
        self,
        role: Role,
        messages: list[AnyMessage],
        schema: type[BaseModel] | None = None,
        *,
        request_id: str | None = None,
    ) -> AIMessage | BaseModel:
        """One chat call through the limiters, with timeout and retries.

        Without ``schema`` the result is the model's ``AIMessage``; with a
        ``schema`` it is the parsed Pydantic object the schema describes
        (``None`` on a parse error; Part B fails closed on that).
        ``request_id`` correlates the call with the graph run in the logs
        and must be a UUID string.
        """
        model_id = _model_id(role, self._settings)
        rid = _validated_request_id(request_id)
        result = await self._run(
            model_id, lambda: self._invoke(role, messages, schema), request_id=rid
        )
        return cast("AIMessage | BaseModel", result)

    async def aembed_documents(
        self, texts: list[str], *, request_id: str | None = None
    ) -> list[list[float]]:
        """Document embeddings (``RETRIEVAL_DOCUMENT``) through the wrapper.

        The provider takes at most ``EMBED_BATCH_SIZE`` texts and 20,000
        tokens per request, so bigger inputs are split by both limits here;
        every batch is one provider request with its own limiter pass, quota
        reservation, timeout and retries, and its reported token usage feeds
        the token bucket.
        """
        return await self._embed(texts, _TASK_DOCUMENT, request_id=request_id)

    async def aembed_query(self, text: str, *, request_id: str | None = None) -> list[list[float]]:
        """One query embedding with the ``RETRIEVAL_QUERY`` task type.

        Same wrapper, limiters, cap and timeout as documents; the installed
        SDK uses ``RETRIEVAL_QUERY`` for queries and ``RETRIEVAL_DOCUMENT``
        for documents (round-2 review finding, docs/LOG.md).
        """
        return await self._embed([text], _TASK_QUERY, request_id=request_id)

    async def ainvoke_with_tools(
        self,
        role: Role,
        messages: list[AnyMessage],
        tools: Sequence[Any],
        *,
        request_id: str | None = None,
    ) -> AIMessage:
        """One tool-bound chat call through the same wrapper (M3 Part A).

        The ``tool_agent`` node's ``create_agent`` loop reaches the provider
        through :class:`WrappedChatModel`, which calls this method: the raw
        chat model gets ``.bind_tools(tools)``, and the call passes the
        limiters, the daily cap, the timeout, the retries and the usage
        recording like every other call (TDD 2.1). ``request_id`` correlates
        the call with the graph run and must be a UUID string.
        """
        model_id = _model_id(role, self._settings)
        rid = _validated_request_id(request_id)
        result = await self._run(
            model_id, lambda: self._invoke_with_tools(role, messages, tools), request_id=rid
        )
        return cast(AIMessage, result)

    async def _invoke_with_tools(
        self, role: Role, messages: list[AnyMessage], tools: Sequence[Any]
    ) -> AIMessage:
        model_id = _model_id(role, self._settings)
        model = (
            self._factory(role) if self._factory is not None else chat_model(role, self._settings)
        )
        if tools:
            model = model.bind_tools(list(tools))
        result = await model.ainvoke(messages)
        self._record_usage(model_id, result)
        return cast(AIMessage, result)

    async def _embed(
        self, texts: list[str], task_type: str, *, request_id: str | None = None
    ) -> list[list[float]]:
        model_id = self._settings.embed_model
        rid = _validated_request_id(request_id)
        vectors: list[list[float]] = []
        for batch in _split_embed_batches(texts):
            estimate = sum(_estimated_tokens(t) for t in batch)
            result = await self._run(
                model_id,
                lambda b=batch, e=estimate: self._embed_batch(model_id, b, task_type, e),
                request_id=rid,
                estimate=estimate,
                units=len(batch),
            )
            vectors.extend(cast("list[list[float]]", result))
        return vectors

    async def _invoke(
        self, role: Role, messages: list[AnyMessage], schema: type[BaseModel] | None
    ) -> AIMessage | BaseModel:
        model_id = _model_id(role, self._settings)
        if self._factory is not None:
            model = self._factory(role)
        else:
            model = chat_model(role, self._settings)
        if schema is None:
            result = await model.ainvoke(messages)
            self._record_usage(model_id, result)
            return cast(AIMessage, result)
        # Structured output: include_raw keeps the raw AIMessage so its
        # usage metadata still feeds the token bucket; the caller gets the
        # parsed object, not a stringified message.
        raw_result = await model.with_structured_output(schema, include_raw=True).ainvoke(messages)
        self._record_usage(model_id, raw_result.get("raw"))
        return cast(BaseModel, raw_result.get("parsed"))

    async def _embed_batch(
        self, model_id: str, batch: list[str], task_type: str, reserved: int = 0
    ) -> list[list[float]]:
        """One provider embedding request for one batch.

        The langchain wrapper's ``aembed_documents`` is async but discards
        the response's usage metadata and can split a batch further on
        tokens, so this calls the same underlying async API directly
        (``client.aio.models.embed_content``, embeddings.py:571): exactly
        one provider request per batch, and its reported token usage is
        recorded. ``_split_embed_batches`` has already kept the batch under
        both the item-count and the token limits.
        """
        model = self._factory("embed") if self._factory is not None else embeddings(self._settings)
        response = await model.client.aio.models.embed_content(
            model=self._settings.embed_model,
            contents=[{"parts": [{"text": text}]} for text in batch],
            config={
                "output_dimensionality": self._settings.embed_dimensions,
                "task_type": task_type,
            },
        )
        usage = getattr(response, "usage_metadata", None)
        total = getattr(usage, "total_token_count", None)
        if isinstance(total, int):
            self._limiter(model_id).record_usage(total, reserved)
        return [list(embedding.values) for embedding in response.embeddings]

    async def _run(
        self,
        model_id: str,
        call: Any,
        *,
        request_id: str | None = None,
        estimate: int = 1,
        units: int = 1,
    ) -> Any:
        """Limiters, cap, ``wait_for`` timeout and retries; raises ModelBusy."""
        attempt = 0
        while True:
            _CURRENT_ENTRY.set(await self._limiter(model_id).acquire(estimate))
            await self._reserve(model_id, units)
            started = time.monotonic()
            try:
                result = await asyncio.wait_for(call(), self._call_timeout)
            except Exception as exc:  # noqa: BLE001 - classified below
                elapsed_ms = (time.monotonic() - started) * 1000
                # CLAUDE.md: errors are logged with request id and node.
                base: dict[str, Any] = {
                    "node": "llm",
                    "error": type(exc).__name__,
                    "duration_ms": elapsed_ms,
                }
                if request_id is not None:
                    base["request_id"] = request_id
                if not _is_retryable(exc):
                    _logger.error("model call failed", extra={**base, "event": "model_call"})
                    raise
                attempt += 1
                if attempt > MAX_RETRIES:
                    _logger.error("model busy after retries", extra={**base, "event": "model_busy"})
                    raise ModelBusy(f"{model_id}: busy after {attempt} attempts") from exc
                _logger.warning("model call retrying", extra={**base, "event": "model_retry"})
                # A real rate limit (429) needs the long wait to roll the window;
                # a timeout or a 503 "high demand" is worth a quick retry.
                is_rate_limit = getattr(exc, "code", None) == 429 or type(exc).__name__ in (
                    "ResourceExhausted",
                    "RateLimitError",
                )
                wait = self._backoff_base if is_rate_limit else min(self._backoff_base, 10.0)
                await asyncio.sleep(wait * (2 ** (attempt - 1)))
                continue
            else:
                elapsed_ms = (time.monotonic() - started) * 1000
                extra: dict[str, Any] = {
                    "node": "llm",
                    "event": "model_call",
                    "duration_ms": elapsed_ms,
                }
                if request_id is not None:
                    extra["request_id"] = request_id
                _logger.info("model call finished", extra=extra)
                return result


class WrappedChatModel(BaseChatModel):
    """A chat-model adapter that routes every call through the wrapper (M3).

    ``create_agent`` needs a ``BaseChatModel``; handing it the raw model from
    the provider would bypass the limiters, the daily cap, the timeout, the
    retries and the usage accounting (TDD 2.1, M3 Part A review). This adapter
    remembers the bound tools and answers each model invocation with
    :meth:`Llm.ainvoke_with_tools`, so every agent call — the tool call and
    the final answer alike — passes the wrapper. ``_generate`` is sync-only
    and raises: the agent loop runs asynchronously.
    """

    _llm: Any
    _role: Role = "smart"
    _request_id: str | None = None
    _tools: tuple[Any, ...] = ()

    def __init__(self, llm: Any, role: Role = "smart", request_id: str | None = None) -> None:
        super().__init__()
        self._llm = llm
        self._role = role
        self._request_id = request_id

    @property
    def _llm_type(self) -> str:
        return "wrapped-chat"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> WrappedChatModel:
        """Return a copy that remembers ``tools``; the original is untouched."""
        del tool_choice, kwargs
        bound = WrappedChatModel(self._llm, self._role, self._request_id)
        bound._tools = tuple(tools)
        return bound

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        message = await self._llm.ainvoke_with_tools(
            self._role, list(messages), list(self._tools), request_id=self._request_id
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("WrappedChatModel is async-only; the agent loop uses ainvoke")
