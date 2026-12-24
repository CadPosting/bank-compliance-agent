"""M2 Part A unit tests for ``app/llm.py``. Fake models only, no network.

The five tests the spec names:

1. the limiter delays a call once requests per minute are used up;
2. a call is refused at the daily cap;
3. a 429 is retried, then ``ModelBusy``;
4. a call that hangs is cancelled at the deadline, and the fake saw the
   cancellation (M2 requirement, docs/LOG.md);
5. no SDK retries are configured.

Plus the review fixes: UTC day keys, validated request ids, a Postgres
default counter, structured output returning the parsed object, and
embedding batches that each pass the limiters and the cap.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from app.config import get_settings
from app.llm import (
    EMBED_BATCH_SIZE,
    InMemoryRateLimiter,
    Llm,
    MemoryDailyCounter,
    ModelBusy,
    PgDailyCounter,
    QuotaExhausted,
    _quota_day,
    _validated_request_id,
    chat_model,
    embeddings,
)


class FakeModel:
    """Fake chat model. ``behavior`` decides what ``ainvoke`` does."""

    def __init__(self, behavior: str = "ok") -> None:
        self.behavior = behavior
        self.calls = 0
        self.saw_cancel = False
        self.used_schema = False
        self._schema: type[BaseModel] | None = None
        self._include_raw = False

    def with_structured_output(self, schema: Any, *, include_raw: bool = False) -> FakeModel:
        self.used_schema = True
        self._schema = schema
        self._include_raw = include_raw
        return self

    async def ainvoke(self, messages: Any) -> AIMessage | dict[str, Any]:
        self.calls += 1
        if self.behavior == "hang":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.saw_cancel = True
                raise
        if self.behavior == "429":
            msg = "429 Resource exhausted"
            raise RuntimeError(msg)
        msg = AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        )
        if self._schema is not None:
            assert self._include_raw, "the wrapper must ask for the raw message"
            return {
                "raw": msg,
                "parsed": self._schema.model_construct(label="ok"),
                "error": None,
            }
        return msg


class FakeEmbedding:
    """One element of a fake ``embed_content`` response."""

    def __init__(self, values: list[float]) -> None:
        self.values = values


class FakeEmbedResponse:
    def __init__(self, values: list[list[float]], total_tokens: int) -> None:
        self.embeddings = [FakeEmbedding(v) for v in values]
        self.usage_metadata = SimpleNamespace(total_token_count=total_tokens)


class FakeAsyncModels:
    """Fake ``client.aio.models``: records calls, returns fake responses."""

    def __init__(self) -> None:
        self.calls = 0
        self.last_config: dict[str, Any] | None = None
        self.call_sizes: list[int] = []

    async def embed_content(
        self, *, model: str, contents: Any, config: dict[str, Any]
    ) -> FakeEmbedResponse:
        self.calls += 1
        self.last_config = config
        texts = [c["parts"][0]["text"] for c in contents]
        self.call_sizes.append(len(texts))
        return FakeEmbedResponse([[0.0] * 768 for _ in texts], total_tokens=10)


class FakeEmbeddings:
    """Fake embeddings model with the real SDK's ``client.aio`` shape."""

    def __init__(self) -> None:
        self.models = FakeAsyncModels()
        self.client = SimpleNamespace(aio=SimpleNamespace(models=self.models))


# (1) the limiter delays a call once requests per minute are used up


async def test_limiter_delays_call_when_rpm_used_up() -> None:
    limiter = InMemoryRateLimiter(rpm=2, tpm=1_000_000, window_seconds=0.3)
    await limiter.acquire()
    await limiter.acquire()
    started = time.monotonic()
    await limiter.acquire()  # third call must wait for the window to slide
    elapsed = time.monotonic() - started
    assert elapsed >= 0.2, f"third call was not delayed ({elapsed:.3f}s)"


async def test_limiter_token_bucket_blocks_when_usage_exceeds_tpm() -> None:
    limiter = InMemoryRateLimiter(rpm=1000, tpm=100, window_seconds=1.0)
    entry = await limiter.acquire()
    limiter.record_usage(100, entry=entry)  # window now full until it rolls
    started = time.monotonic()
    await limiter.acquire()
    assert time.monotonic() - started >= 0.005


# (2) a call is refused at the daily cap


async def test_call_refused_at_daily_cap(full_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAILY_CAP", "2")
    settings = get_settings()
    fake = FakeModel()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake)
    messages = [HumanMessage(content="hello")]
    await llm.ainvoke("fast", messages)
    await llm.ainvoke("fast", messages)
    with pytest.raises(QuotaExhausted):
        await llm.ainvoke("fast", messages)
    assert fake.calls == 2, "the third call was sent before the cap refused it"


async def test_daily_cap_counts_each_model_separately(
    full_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAILY_CAP", "1")
    settings = get_settings()
    counter = MemoryDailyCounter()
    llm = Llm(settings, daily_counter=counter, model_factory=lambda role: FakeModel())
    await llm.ainvoke("fast", [HumanMessage(content="a")])
    with pytest.raises(QuotaExhausted):
        await llm.ainvoke("fast", [HumanMessage(content="b")])
    # a different model has its own row
    await llm.ainvoke("smart", [HumanMessage(content="c")])


# (3) a 429 is retried, then ModelBusy


async def test_429_retried_then_model_busy(full_env: None) -> None:
    settings = get_settings()
    fake = FakeModel(behavior="429")
    llm = Llm(
        settings,
        daily_counter=MemoryDailyCounter(),
        model_factory=lambda role: fake,
        backoff_base=0.0,
    )
    with pytest.raises(ModelBusy):
        await llm.ainvoke("fast", [HumanMessage(content="hello")])
    # at most 2 attempts: one initial call plus one retry
    assert fake.calls == 2


# (4) a hanging call is cancelled at the deadline, and the fake saw it


async def test_hanging_call_is_cancelled_at_deadline(full_env: None) -> None:
    settings = get_settings()
    fake = FakeModel(behavior="hang")
    llm = Llm(
        settings,
        daily_counter=MemoryDailyCounter(),
        model_factory=lambda role: fake,
        backoff_base=0.0,
        call_timeout=0.05,
    )
    started = time.monotonic()
    with pytest.raises(ModelBusy):
        await llm.ainvoke("fast", [HumanMessage(content="hello")])
    assert time.monotonic() - started < 2.0, "the deadline did not cut the call short"
    assert fake.saw_cancel, "the fake never saw the cancellation"
    assert fake.calls == 2, "expected the initial attempt plus one retry"


# (5) no SDK retries are configured


def test_no_sdk_retries_on_any_built_model(full_env: None) -> None:
    settings = get_settings()
    # The installed google-genai SDK turns max_retries=0 into 1, so 1 is
    # passed explicitly: one attempt, no retries (M0).
    for role in ("smart", "fast", "judge"):
        model = chat_model(role, settings)
        assert getattr(model, "max_retries", None) == 1, role
    embed = embeddings(settings)
    assert embed is not None
    # The embeddings model has no SDK retry knob at all; the wrapper's
    # timeout and retry cap are the only limits on that path.
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    assert "max_retries" not in GoogleGenerativeAIEmbeddings.model_fields


def test_groq_fast_model_has_no_sdk_retries(
    full_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_PROVIDER", "groq")
    monkeypatch.setenv("MODEL_FAST", "llama-3.3-70b-versatile")
    settings = get_settings()
    model = chat_model("fast", settings)
    assert getattr(model, "max_retries", None) == 0


# Review fixes: UTC day keys, request ids, default counter, structured
# output, embedding batches.


def test_quota_day_is_the_pacific_day() -> None:
    from zoneinfo import ZoneInfo

    assert _quota_day() == datetime.now(ZoneInfo("America/Los_Angeles")).date()


async def test_memory_counter_keys_on_the_quota_day() -> None:
    counter = MemoryDailyCounter()
    await counter.increment("m")
    assert counter._counts == {("m", _quota_day()): 1}


async def test_memory_try_reserve_refuses_a_reservation_over_the_cap() -> None:
    # Codex finding: a refused reservation must leave the count untouched,
    # so a smaller request that still fits is not blocked.
    counter = MemoryDailyCounter()
    counter._counts[("m", _quota_day())] = 950
    assert await counter.try_reserve("m", 100, 1000) is None
    assert counter._counts[("m", _quota_day())] == 950
    assert await counter.try_reserve("m", 50, 1000) == 1000


def test_request_id_validation_drops_non_uuids() -> None:
    good = str(uuid.uuid4())
    assert _validated_request_id(None) is None
    assert _validated_request_id("") is None
    assert _validated_request_id("not-a-uuid") is None
    assert _validated_request_id("  ") is None
    assert _validated_request_id(good) == good


@pytest.mark.real_counter
def test_default_daily_counter_is_pg(full_env: None) -> None:
    settings = get_settings()
    llm = Llm(settings)  # no counter injected; must not connect either
    assert isinstance(llm._counter, PgDailyCounter)


async def test_ainvoke_records_usage_and_returns_parsed_object(full_env: None) -> None:
    settings = get_settings()
    fake = FakeModel()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake)

    class Out(BaseModel):
        label: str

    result = await llm.ainvoke("fast", [HumanMessage(content="hello")], schema=Out)
    assert isinstance(result, Out), "structured output must return the parsed object"
    assert result.label == "ok"
    assert fake.used_schema
    # the raw message's usage still feeds the token bucket
    limiter = next(iter(llm._limiters.values()))
    assert limiter.used_tokens() == pytest.approx(8)


async def test_aembed_documents_goes_through_the_wrapper(full_env: None) -> None:
    settings = get_settings()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake_embed)
    vectors = await llm.aembed_documents(["metin"])
    assert vectors == [[0.0] * 768]
    assert fake_embed.models.calls == 1
    # documents use the RETRIEVAL_DOCUMENT task type (round-2 finding)
    assert fake_embed.models.last_config is not None
    assert fake_embed.models.last_config["task_type"] == "RETRIEVAL_DOCUMENT"
    # the batch's reported usage feeds the embedding token bucket
    limiter = llm._limiter(settings.embed_model)
    assert limiter.used_tokens() == pytest.approx(10)


async def test_aembed_query_uses_the_query_task_type(full_env: None) -> None:
    settings = get_settings()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake_embed)
    vectors = await llm.aembed_query("sorgu")
    assert vectors == [[0.0] * 768]
    assert fake_embed.models.calls == 1
    assert fake_embed.models.last_config is not None
    assert fake_embed.models.last_config["task_type"] == "RETRIEVAL_QUERY"


async def test_aembed_documents_splits_inputs_into_provider_batches(
    full_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAILY_CAP_EMBED", "1000")  # 250 texts count as 250 requests
    settings = get_settings()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake_embed)
    texts = [f"metin {i}" for i in range(250)]
    vectors = await llm.aembed_documents(texts)
    assert len(vectors) == 250
    # 100 + 100 + 50: one provider request per batch, never one big call
    assert fake_embed.models.call_sizes == [100, 100, 50]
    assert fake_embed.models.last_config is not None


async def test_aembed_documents_splits_by_estimated_tokens(full_env: None) -> None:
    # Round-3 finding: the token estimate is the UTF-8 byte length (a token
    # is never shorter than one byte). Each text is 3,000 bytes and a batch
    # holds at most EMBED_BATCH_TOKENS = 12,000, so 5 texts go out as 4 + 1
    # (15,000 in total, inside one EMBED_TPM window, so the test never waits).
    settings = get_settings()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake_embed)
    texts = ["x" * 3_000] * 5
    vectors = await llm.aembed_documents(texts)
    assert len(vectors) == 5
    assert fake_embed.models.call_sizes == [4, 1]


async def test_aembed_documents_rejects_oversized_single_input(full_env: None) -> None:
    # A single text over EMBED_BATCH_TOKENS (12,000 bytes) raises ValueError before any call.
    settings = get_settings()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake_embed)
    with pytest.raises(ValueError):
        await llm.aembed_documents(["x" * 12_001])
    assert fake_embed.models.calls == 0, "the oversized input reached the provider anyway"


async def test_aembed_cap_applies_per_batch(
    full_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The cap counts texts (Gemini counts each text as a request): room for
    # exactly two full batches; the third is refused before the provider call.
    monkeypatch.setenv("DAILY_CAP_EMBED", str(EMBED_BATCH_SIZE * 2))
    settings = get_settings()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=MemoryDailyCounter(), model_factory=lambda role: fake_embed)
    texts = [f"metin {i}" for i in range(EMBED_BATCH_SIZE * 2 + 10)]
    with pytest.raises(QuotaExhausted):
        await llm.aembed_documents(texts)
    assert fake_embed.models.calls == 2


async def test_rejected_batch_leaves_the_counter_untouched(
    full_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex finding: at 950/1000 used, a 100-text batch must be refused
    # without moving the counter (it used to go to 1050 and block smaller
    # requests); a 50-text batch still fits afterwards.
    monkeypatch.setenv("DAILY_CAP_EMBED", "1000")
    settings = get_settings()
    counter = MemoryDailyCounter()
    counter._counts[(settings.embed_model, _quota_day())] = 950
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=counter, model_factory=lambda role: fake_embed)
    with pytest.raises(QuotaExhausted):
        await llm.aembed_documents([f"metin {i}" for i in range(EMBED_BATCH_SIZE)])
    assert sum(counter._counts.values()) == 950, "the refused batch moved the counter"
    assert fake_embed.models.calls == 0, "the refused batch reached the provider"
    assert len(await llm.aembed_documents([f"metin {i}" for i in range(50)])) == 50
    assert sum(counter._counts.values()) == 1000


async def test_limiter_reserves_the_estimate_up_front() -> None:
    # Gemini embeddings report no usage, so the estimate must drain the bucket
    # at acquire time or a burst of batches overruns the provider's TPM.
    from app.llm import InMemoryRateLimiter

    limiter = InMemoryRateLimiter(rpm=100, tpm=1000, window_seconds=60.0)
    await limiter.acquire(800)
    started = asyncio.get_running_loop().time()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(limiter.acquire(800), 0.2)
    assert asyncio.get_running_loop().time() - started >= 0.15


async def test_reported_usage_corrects_the_reservation() -> None:
    from app.llm import InMemoryRateLimiter

    limiter = InMemoryRateLimiter(rpm=100, tpm=1000, window_seconds=60.0)
    entry = await limiter.acquire(800)
    limiter.record_usage(100, reserved=800, entry=entry)  # real usage was lower
    await asyncio.wait_for(limiter.acquire(800), 0.5)


async def test_window_never_allows_more_than_tpm_in_60_seconds() -> None:
    # Codex live-run review: a refilling bucket let ~2x TPM through in one window.
    from app.llm import InMemoryRateLimiter

    limiter = InMemoryRateLimiter(rpm=100, tpm=1000, window_seconds=60.0)
    await limiter.acquire(600)
    await limiter.acquire(400)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(limiter.acquire(1), 0.3)


async def test_entries_leave_the_window() -> None:
    from app.llm import InMemoryRateLimiter

    limiter = InMemoryRateLimiter(rpm=100, tpm=1000, window_seconds=0.2)
    await limiter.acquire(1000)
    await asyncio.wait_for(limiter.acquire(1000), 1.5)


async def test_usage_corrects_only_its_own_entry() -> None:
    # Codex live-run review round 2: concurrent calls must not touch each
    # other's reservations.
    from app.llm import InMemoryRateLimiter

    limiter = InMemoryRateLimiter(rpm=100, tpm=1000, window_seconds=60.0)
    first = await limiter.acquire(300)
    await limiter.acquire(500)
    limiter.record_usage(50, entry=first)  # the older call finishes
    assert limiter.used_tokens() == pytest.approx(550)


# (M3 Part A review) WrappedChatModel: the create_agent adapter


class _RecordingGateway:
    """Records the tool-bound calls the adapter makes; returns a fixed reply."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Any], str | None]] = []

    async def ainvoke_with_tools(
        self, role: str, messages: list[Any], tools: list[Any], *, request_id: str | None = None
    ) -> AIMessage:
        self.calls.append((role, list(tools), request_id))
        return AIMessage(content="tool-bound reply")


class _FakeTool:
    name = "fake_tool"


async def test_wrapped_model_routes_agent_calls_through_the_wrapper() -> None:
    from app.llm import WrappedChatModel

    gateway = _RecordingGateway()
    tool = _FakeTool()
    rid = "11111111-2222-3333-4444-555555555555"
    model = WrappedChatModel(gateway, "smart", rid).bind_tools([tool])
    result = await model.ainvoke([HumanMessage(content="usd try?")])
    assert result.content == "tool-bound reply"
    assert gateway.calls == [("smart", [tool], rid)]


async def test_bind_tools_returns_a_copy_and_leaves_the_original_unbound() -> None:
    from app.llm import WrappedChatModel

    gateway = _RecordingGateway()
    tool = _FakeTool()
    model = WrappedChatModel(gateway, "smart")
    bound = model.bind_tools([tool])
    assert bound is not model
    # The original still has no tools; only the copy passes the bound tool.
    await model.ainvoke([HumanMessage(content="x")])
    await bound.ainvoke([HumanMessage(content="x")])
    assert gateway.calls[0][1] == []
    assert gateway.calls[1][1] == [tool]


async def test_wrapped_model_sync_generate_raises() -> None:
    from app.llm import WrappedChatModel

    model = WrappedChatModel(_RecordingGateway())
    with pytest.raises(NotImplementedError):
        model.invoke([HumanMessage(content="x")])


@pytest.mark.parametrize(
    ("utc_instant", "pacific_day"),
    [
        ("2026-12-23T07:59:00+00:00", "2026-12-22"),  # winter, PST = UTC-8
        ("2026-12-23T08:00:00+00:00", "2026-12-23"),  # Pacific midnight
        ("2026-07-01T06:59:00+00:00", "2026-06-30"),  # summer, PDT = UTC-7
        ("2026-07-01T07:00:00+00:00", "2026-07-01"),
    ],
)
async def test_quota_day_rolls_over_at_pacific_midnight(
    monkeypatch: pytest.MonkeyPatch, utc_instant: str, pacific_day: str
) -> None:
    import app.llm as llm_mod

    frozen = datetime.fromisoformat(utc_instant)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[no-untyped-def,override]
            return frozen.astimezone(tz) if tz else frozen

    monkeypatch.setattr(llm_mod, "datetime", FrozenDatetime)
    assert llm_mod._quota_day().isoformat() == pacific_day
    counter = MemoryDailyCounter()
    await counter.increment("m")
    assert list(counter._counts) == [("m", llm_mod._quota_day())]


async def test_embedding_batches_count_one_request_per_text(full_env: None) -> None:
    # Gemini counts each text in an embed batch toward the 1,000/day limit.
    settings = get_settings()
    counter = MemoryDailyCounter()
    fake_embed = FakeEmbeddings()
    llm = Llm(settings, daily_counter=counter, model_factory=lambda role: fake_embed)
    await llm.aembed_documents(["kısa metin"] * 7)
    assert sum(counter._counts.values()) == 7


def test_provider_503_is_retryable() -> None:
    from app.llm import _is_retryable

    class GoogleAPIError(Exception):
        pass

    assert _is_retryable(GoogleAPIError("503 UNAVAILABLE. high demand"))

    class ServerError(Exception):
        code = 503

    assert _is_retryable(ServerError("x"))
    assert not _is_retryable(ValueError("400 bad request"))


@pytest.mark.real_counter
async def test_pg_counter_replaces_a_pool_whose_open_failed() -> None:
    # A Neon cold start beat the open timeout; the failed pool is closed for
    # good, so the counter must build a fresh one and keep working.
    from app.llm import PgDailyCounter

    class Cursor:
        async def fetchone(self) -> tuple[int]:
            return (1,)

    class Conn:
        async def execute(self, *a: Any, **k: Any) -> Cursor:
            return Cursor()

        async def commit(self) -> None:
            return None

    class Pool:
        def __init__(self, fail: bool) -> None:
            self.closed = True
            self._opened = False
            self.fail = fail

        async def open(self, wait: bool = True, timeout: float = 0) -> None:
            # psycopg flips closed=False before the wait finishes.
            self._opened = True
            self.closed = False
            await asyncio.sleep(0.01)
            if self.fail:
                self.closed = True
                raise TimeoutError("cold start")

        async def close(self) -> None:
            self.closed = True

        def connection(self) -> Any:
            from contextlib import asynccontextmanager

            @asynccontextmanager
            async def cm() -> Any:
                yield Conn()

            return cm()

    made: list[Pool] = []

    def factory() -> Pool:
        made.append(Pool(fail=False))
        return made[-1]

    counter = PgDailyCounter(Pool(fail=True), factory)
    # Two overlapping first calls: both see the failure, neither uses a
    # half-open pool.
    results = await asyncio.gather(
        counter.increment("m"), counter.increment("m"), return_exceptions=True
    )
    assert any(isinstance(r, TimeoutError) for r in results)
    assert await counter.increment("m") == 1  # fresh pool, works
    assert not made[-1].closed
    await counter.close()
    assert made[-1].closed
