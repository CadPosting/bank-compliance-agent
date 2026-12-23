"""Tests for the FastAPI backend (EP-M5-1, TDD 1.3, 1.4, 7, 8, 11).

Uses httpx ``ASGITransport`` and ``fastapi.testclient.TestClient`` with a fake
graph so no real model calls, database connections, or secrets are needed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import h11
import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from uvicorn.protocols.http.flow_control import FlowControl
from uvicorn.protocols.http.h11_impl import RequestResponseCycle

import app.api.main as api_main
from app.api.limits import (
    DAILY_BUCKET_THREADS,
    DAILY_BUCKET_TURNS,
    QUOTA_EXHAUSTED_MESSAGE,
    RollingWindowLimiter,
    ThreadLockCapacityError,
    ThreadLockRegistry,
    parse_rate_limit,
)
from app.api.main import MAX_BODY_BYTES, create_app
from app.api.main import app as module_app
from app.config import Settings
from app.graph.build import build_graph
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import GuardOutput
from app.graph.nodes.router import RouterOutput
from app.graph.prompts import REFUSALS
from app.llm import MemoryDailyCounter, ModelBusy, PgDailyCounter, QuotaExhausted
from app.logging import JsonFormatter
from tests.graph.fakes import FakeLlm, FakeStore, ai, make_deps, tool_call


def _test_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "google_api_key": "test-google-key",
        "database_url": "postgresql://app:app@localhost:5432/agent",
        "langsmith_api_key": "test-langsmith-key",
        "langsmith_tracing": False,
        "allowed_origins": ["https://app.example.com"],
        "rate_limit": "20/minute",
    }
    data.update(overrides)
    return Settings(**data)


@dataclass
class _FakeInterrupt:
    value: Any


@dataclass
class _FakeTask:
    interrupts: tuple[_FakeInterrupt, ...] = ()


@dataclass
class _FakeSnapshot:
    values: dict[str, Any]
    tasks: tuple[_FakeTask, ...] = ()


class FakeGraph:
    """Scripted async graph recording inputs and yielding stream updates."""

    def __init__(
        self,
        *,
        message_updates: list[dict[str, Any]] | None = None,
        resume_updates: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
        snapshot: _FakeSnapshot | None = None,
    ) -> None:
        self.message_updates = message_updates if message_updates is not None else []
        self.resume_updates = resume_updates if resume_updates is not None else []
        self.error = error
        self.snapshot = snapshot or _FakeSnapshot(values={})
        self.calls: list[tuple[Any, dict[str, Any], str]] = []

    async def astream(
        self,
        graph_input: Any,
        *,
        config: dict[str, Any],
        stream_mode: str = "updates",
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls.append((graph_input, config, stream_mode))
        if self.error is not None:
            raise self.error
        updates = self.resume_updates if isinstance(graph_input, Command) else self.message_updates
        for item in updates:
            yield item

    async def aget_state(self, config: dict[str, Any]) -> _FakeSnapshot:
        _ = config
        return self.snapshot


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw SSE text into ``[(event_name, json_payload), ...]``."""
    events: list[tuple[str, dict[str, Any]]] = []
    normalized = body.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def _db_ok() -> bool:
    return True


async def _db_down() -> bool:
    return False


def _make_client(
    graph: FakeGraph,
    *,
    db_ok: bool = True,
    client_addr: tuple[str, int] = ("127.0.0.1", 50000),
    **app_kwargs: Any,
) -> httpx.AsyncClient:
    settings = app_kwargs.pop("settings", _test_settings())
    app_kwargs.setdefault("daily_budget", MemoryDailyCounter())
    api = create_app(
        settings=settings,
        graph=graph,
        db_checker=_db_ok if db_ok else _db_down,
        **app_kwargs,
    )
    transport = httpx.ASGITransport(app=api, client=client_addr)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


def test_module_app_object_exists() -> None:
    assert isinstance(module_app, FastAPI)


def test_health_ok_and_request_id_header() -> None:
    api = create_app(settings=_test_settings(), graph=FakeGraph(), db_checker=_db_ok)
    with TestClient(api) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": True}
    rid = response.headers.get("x-request-id")
    assert rid is not None
    assert uuid.UUID(rid).version == 4
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("referrer-policy") == "no-referrer"
    assert response.headers.get("x-frame-options") == "DENY"


def test_health_degraded_when_db_down() -> None:
    api = create_app(
        settings=_test_settings(),
        graph=FakeGraph(),
        db_checker=_db_down,
        daily_budget=MemoryDailyCounter(),
    )
    with TestClient(api) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": False}


def test_health_stays_200_if_db_checker_raises() -> None:
    async def _boom() -> bool:
        raise RuntimeError("db timeout secret")

    api = create_app(
        settings=_test_settings(),
        graph=FakeGraph(),
        db_checker=_boom,
        daily_budget=MemoryDailyCounter(),
    )
    with TestClient(api) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": False}


async def test_create_thread_returns_uuid4() -> None:
    async with _make_client(FakeGraph()) as client:
        response = await client.post("/threads")
    assert response.status_code == 200
    tid = response.json()["thread_id"]
    assert uuid.UUID(tid).version == 4


async def test_create_thread_rate_limit_and_daily_cap() -> None:
    async with _make_client(
        FakeGraph(),
        thread_rate_limit="2/minute",
        daily_thread_budget=10,
    ) as client:
        assert (await client.post("/threads")).status_code == 200
        assert (await client.post("/threads")).status_code == 200
        r3 = await client.post("/threads")
        assert r3.status_code == 429
        assert "retry-after" in r3.headers
        assert set(r3.json().keys()) == {"message"}
        assert isinstance(r3.json()["message"], str) and r3.json()["message"]

    async with _make_client(
        FakeGraph(),
        thread_rate_limit="10/minute",
        daily_thread_budget=1,
    ) as client:
        assert (await client.post("/threads")).status_code == 200
        r2 = await client.post("/threads")
        assert r2.status_code == 503
        assert r2.json() == {"message": QUOTA_EXHAUSTED_MESSAGE}


async def test_message_over_2000_chars_returns_422_without_echo() -> None:
    secret_text = "TCKN 12345678901 " + ("a" * 2000)
    graph = FakeGraph()
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        response = await client.post(f"/threads/{tid}/messages", json={"text": secret_text})
    assert response.status_code == 422
    assert response.json() == {"message": "Invalid request."}
    assert "12345678901" not in response.text
    assert secret_text not in response.text
    assert "loc" not in response.text
    assert graph.calls == []


async def test_validation_error_extra_field_name_never_echoed() -> None:
    pii_key = "TCKN 12345678901 user@example.com"
    graph = FakeGraph()
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        response = await client.post(
            f"/threads/{tid}/messages",
            json={"text": "hello", pii_key: "secret-value"},
        )
    assert response.status_code == 422
    assert response.json() == {"message": "Invalid request."}
    assert "12345678901" not in response.text
    assert "user@example.com" not in response.text
    assert "secret-value" not in response.text
    assert "loc" not in response.text
    assert graph.calls == []


async def test_message_bad_inputs_return_422() -> None:
    graph = FakeGraph()
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        r_blank = await client.post(f"/threads/{tid}/messages", json={"text": "   "})
        assert r_blank.status_code == 422
        assert r_blank.json() == {"message": "Invalid request."}

        r_extra = await client.post(f"/threads/{tid}/messages", json={"text": "hi", "extra": 1})
        assert r_extra.status_code == 422
        assert r_extra.json() == {"message": "Invalid request."}
    assert graph.calls == []


@pytest.mark.parametrize(
    "bad_id",
    [
        "not-a-uuid",
        str(uuid.uuid1()),
        str(uuid.uuid3(uuid.NAMESPACE_DNS, "example.com")),
        str(uuid.uuid5(uuid.NAMESPACE_DNS, "example.com")),
        "00000000-0000-0000-0000-000000000000",
        str(uuid.uuid4()).upper(),
    ],
)
async def test_thread_endpoints_reject_non_uuid4_with_404(bad_id: str) -> None:
    graph = FakeGraph()
    counter = MemoryDailyCounter()
    async with _make_client(graph, daily_budget=counter, daily_turn_budget=1) as client:
        r_msg = await client.post(f"/threads/{bad_id}/messages", json={"text": "hi"})
        r_res = await client.post(f"/threads/{bad_id}/resume", json={"action": "approve"})
        r_get = await client.get(f"/threads/{bad_id}")
    for resp in (r_msg, r_res, r_get):
        assert resp.status_code == 404
        assert resp.json() == {"message": "Not found."}
    assert graph.calls == []
    assert counter._counts == {}


async def test_rate_limit_429_on_messages() -> None:
    settings = _test_settings(rate_limit="2/minute")
    tid = str(uuid.uuid4())
    graph = FakeGraph(message_updates=[{"refuse": {"answer": "Refused.", "citations": []}}])
    async with _make_client(graph, settings=settings) as client:
        r1 = await client.post(f"/threads/{tid}/messages", json={"text": "first"})
        r2 = await client.post(f"/threads/{tid}/messages", json={"text": "second"})
        r3 = await client.post(f"/threads/{tid}/messages", json={"text": "third"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["retry-after"]) >= 1
    assert set(r3.json().keys()) == {"message"}
    assert "detail" not in r3.json()


async def test_global_per_minute_cap_and_daily_budget() -> None:
    settings = _test_settings(rate_limit="20/minute")
    graph = FakeGraph(message_updates=[{"refuse": {"answer": "Refused.", "citations": []}}])
    api = create_app(
        settings=settings,
        graph=graph,
        db_checker=_db_ok,
        global_rate_limit="2/minute",
        daily_turn_budget=5,
        daily_budget=MemoryDailyCounter(),
    )
    tid = str(uuid.uuid4())
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api, client=("10.0.0.1", 1000)),
            base_url="http://testserver",
        ) as c1,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api, client=("10.0.0.2", 1000)),
            base_url="http://testserver",
        ) as c2,
    ):
        assert (await c1.post(f"/threads/{tid}/messages", json={"text": "one"})).status_code == 200
        assert (await c2.post(f"/threads/{tid}/messages", json={"text": "two"})).status_code == 200
        r_global = await c2.post(f"/threads/{tid}/messages", json={"text": "three"})
        assert r_global.status_code == 503
        assert int(r_global.headers["retry-after"]) >= 1
        assert r_global.json() == {"message": QUOTA_EXHAUSTED_MESSAGE}

    # Daily budget triggers 503 with exact SEC-13 message.
    async with _make_client(
        graph,
        settings=settings,
        global_rate_limit="20/minute",
        daily_turn_budget=1,
    ) as client:
        assert (
            await client.post(f"/threads/{tid}/messages", json={"text": "ok"})
        ).status_code == 200
        r_budget = await client.post(f"/threads/{tid}/resume", json={"action": "approve"})
        assert r_budget.status_code == 503
        assert r_budget.json() == {"message": QUOTA_EXHAUSTED_MESSAGE}


async def test_daily_budget_uses_expected_keys_and_persists_across_app_restart() -> None:
    shared_counter = MemoryDailyCounter()
    graph = FakeGraph(message_updates=[{"refuse": {"answer": "Refused.", "citations": []}}])
    tid = str(uuid.uuid4())

    # First app instance consumes 1 thread and 1 turn.
    async with _make_client(
        graph,
        daily_budget=shared_counter,
        daily_thread_budget=1,
        daily_turn_budget=1,
    ) as c1:
        assert (await c1.post("/threads")).status_code == 200
        assert (await c1.post(f"/threads/{tid}/messages", json={"text": "one"})).status_code == 200

    keys = {bucket for bucket, _day in shared_counter._counts}
    assert keys == {DAILY_BUCKET_THREADS, DAILY_BUCKET_TURNS}
    assert DAILY_BUCKET_THREADS == "api-threads"
    assert DAILY_BUCKET_TURNS == "api-turns"

    # Second app instance sharing the persistent counter sees exhausted caps immediately.
    async with _make_client(
        graph,
        daily_budget=shared_counter,
        daily_thread_budget=1,
        daily_turn_budget=1,
    ) as c2:
        r_thread = await c2.post("/threads")
        assert r_thread.status_code == 503
        assert r_thread.json() == {"message": QUOTA_EXHAUSTED_MESSAGE}

        r_turn = await c2.post(f"/threads/{tid}/messages", json={"text": "two"})
        assert r_turn.status_code == 503
        assert r_turn.json() == {"message": QUOTA_EXHAUSTED_MESSAGE}


@pytest.mark.real_counter
def test_default_daily_budget_uses_pg_daily_counter() -> None:
    api = create_app(settings=_test_settings(), graph=FakeGraph(), db_checker=_db_ok)
    assert isinstance(api.state.daily_budget, PgDailyCounter)


async def test_request_body_byte_limit_enforced_before_parsing() -> None:
    graph = FakeGraph(message_updates=[{"refuse": {"answer": "Refused.", "citations": []}}])
    tid = str(uuid.uuid4())

    async with _make_client(graph) as client:
        # Oversized Content-Length (padded whitespace/extra field) -> 413.
        oversized = json.dumps({"text": "ok", "pad": "x" * MAX_BODY_BYTES}).encode("utf-8")
        r_cl = await client.post(
            f"/threads/{tid}/messages",
            content=oversized,
            headers={"content-type": "application/json"},
        )
        assert r_cl.status_code == 413
        assert r_cl.json() == {"message": "Request body is too large."}
        assert r_cl.headers.get("x-request-id") is not None

        # Chunked body without Content-Length stops receiving early once limit is exceeded.
        chunks_sent = 0

        async def _chunked_body() -> AsyncIterator[bytes]:
            nonlocal chunks_sent
            for i in range(20):
                chunks_sent += 1
                if i == 0:
                    yield b'{"text":"'
                else:
                    yield b"a" * 2048

        r_chunked = await client.post(
            f"/threads/{tid}/messages",
            content=_chunked_body(),
            headers={"content-type": "application/json"},
        )
        assert r_chunked.status_code == 413
        assert r_chunked.json() == {"message": "Request body is too large."}
        assert chunks_sent < 20

        # Valid UTF-8 Turkish text under MAX_BODY_BYTES succeeds.
        turkish = json.dumps({"text": "şğıöü" * 300}, ensure_ascii=False).encode("utf-8")
        assert len(turkish) < MAX_BODY_BYTES
        r_ok = await client.post(
            f"/threads/{tid}/messages",
            content=turkish,
            headers={"content-type": "application/json"},
        )
        assert r_ok.status_code == 200

    assert len(graph.calls) == 1


async def test_request_body_byte_limit_catches_lying_content_length() -> None:
    api = create_app(
        settings=_test_settings(),
        graph=FakeGraph(),
        db_checker=_db_ok,
        daily_budget=MemoryDailyCounter(),
    )
    tid = str(uuid.uuid4())
    messages_sent: list[dict[str, Any]] = []
    sent_body = False

    async def _receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": b"x" * (MAX_BODY_BYTES + 1), "more_body": False}
        return {"type": "http.disconnect"}

    async def _send(message: dict[str, Any]) -> None:
        messages_sent.append(message)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/threads/{tid}/messages",
        "raw_path": f"/threads/{tid}/messages".encode(),
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", b"10"),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    await api(scope, _receive, _send)
    assert messages_sent[0]["status"] == 413
    assert json.loads(messages_sent[1]["body"]) == {"message": "Request body is too large."}


async def test_concurrent_message_and_resume_serialized_per_thread() -> None:
    in_flight_per_thread: dict[str, int] = {}
    max_in_flight_per_thread: dict[str, int] = {}
    global_in_flight = 0
    max_global_in_flight = 0
    both_different_threads = asyncio.Event()

    class SlowGraph(FakeGraph):
        async def astream(
            self,
            graph_input: Any,
            *,
            config: dict[str, Any],
            stream_mode: str = "updates",
        ) -> AsyncIterator[dict[str, Any]]:
            nonlocal global_in_flight, max_global_in_flight
            tid = config["configurable"]["thread_id"]
            self.calls.append((graph_input, config, stream_mode))
            in_flight_per_thread[tid] = in_flight_per_thread.get(tid, 0) + 1
            max_in_flight_per_thread[tid] = max(
                max_in_flight_per_thread.get(tid, 0), in_flight_per_thread[tid]
            )
            global_in_flight += 1
            max_global_in_flight = max(max_global_in_flight, global_in_flight)
            try:
                if global_in_flight >= 2:
                    both_different_threads.set()
                await asyncio.sleep(0.05)
                yield {"refuse": {"answer": "ok", "citations": []}}
            finally:
                in_flight_per_thread[tid] -= 1
                global_in_flight -= 1

    graph = SlowGraph()
    api = create_app(
        settings=_test_settings(),
        graph=graph,
        db_checker=_db_ok,
        daily_budget=MemoryDailyCounter(),
    )
    tid = str(uuid.uuid4())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://testserver"
    ) as client:
        r1, r2 = await asyncio.gather(
            client.post(f"/threads/{tid}/messages", json={"text": "first"}),
            client.post(f"/threads/{tid}/resume", json={"action": "approve"}),
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert max_in_flight_per_thread[tid] == 1
        assert api.state.thread_locks.active_count == 0

        # Distinct threads can still run concurrently.
        global_in_flight = 0
        max_global_in_flight = 0
        tid_a, tid_b = str(uuid.uuid4()), str(uuid.uuid4())
        ra, rb = await asyncio.gather(
            client.post(f"/threads/{tid_a}/messages", json={"text": "a"}),
            client.post(f"/threads/{tid_b}/messages", json={"text": "b"}),
        )
        assert ra.status_code == 200
        assert rb.status_code == 200
        assert max_global_in_flight == 2
        assert both_different_threads.is_set()
        assert api.state.thread_locks.active_count == 0


async def test_thread_lock_registry_bounded_and_cleans_up() -> None:
    registry = ThreadLockRegistry(max_entries=1)
    with pytest.raises(RuntimeError, match="boom"):
        async with registry.acquire("t1"):
            with pytest.raises(ThreadLockCapacityError):
                async with registry.acquire("t2"):
                    pass
            raise RuntimeError("boom")
    assert registry.active_count == 0


async def test_cors_allow_and_refusal() -> None:
    settings = _test_settings(allowed_origins=["https://app.example.com"])
    async with _make_client(FakeGraph(), settings=settings) as client:
        allowed_res = await client.post("/threads", headers={"Origin": "https://app.example.com"})
        assert allowed_res.status_code == 200
        assert allowed_res.headers.get("access-control-allow-origin") == "https://app.example.com"

        disallowed_res = await client.post(
            "/threads", headers={"Origin": "https://evil.example.com"}
        )
        assert disallowed_res.status_code == 200
        assert "access-control-allow-origin" not in disallowed_res.headers
        assert disallowed_res.headers.get("vary") == "Origin"

        preflight_ok = await client.options(
            "/threads",
            headers={
                "Origin": "https://app.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight_ok.status_code == 204
        assert preflight_ok.headers.get("access-control-allow-origin") == "https://app.example.com"

        preflight_denied = await client.options(
            "/threads",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight_denied.status_code == 400
        assert preflight_denied.json() == {"message": "Disallowed CORS origin."}
        assert "access-control-allow-origin" not in preflight_denied.headers
        assert preflight_denied.headers.get("x-request-id") is not None


def test_cors_rejects_wildcard_and_null() -> None:
    with pytest.raises(ValueError, match="Disallowed CORS origin"):
        create_app(settings=_test_settings(allowed_origins=["*"]), graph=FakeGraph())
    with pytest.raises(ValueError, match="Disallowed CORS origin"):
        create_app(settings=_test_settings(allowed_origins=["null"]), graph=FakeGraph())


async def test_sse_event_order_for_graded_answer() -> None:
    chunk = {
        "chunk_id": "kvkk-6698-en:p7:c1",
        "doc_id": "kvkk-6698-en",
        "page": 7,
        "heading": "Article 7",
        "text": "Personal data must be deleted when grounds cease.",
        "score": 0.91,
    }
    graph = FakeGraph(
        message_updates=[
            {"guard": {"guard_label": "ok"}},
            {"router": {"route": "rag", "language": "en"}},
            {"retrieve": {"chunks": [chunk]}},
            {
                "answer": {
                    "answer": "Delete data [kvkk-6698-en p.7].",
                    "citations": [chunk["chunk_id"]],
                }
            },
            {"grade": {"grade": "supported"}},
        ]
    )
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        response = await client.post(
            f"/threads/{tid}/messages", json={"text": "When must personal data be deleted?"}
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == [
        "progress",
        "progress",
        "progress",
        "progress",
        "progress",
        "answer",
        "done",
    ]
    assert [payload["node"] for name, payload in events if name == "progress"] == [
        "guard",
        "router",
        "retrieve",
        "answer",
        "grade",
    ]
    answer_payload = events[5][1]
    assert answer_payload["text"] == "Delete data [kvkk-6698-en p.7]."
    assert answer_payload["citations"] == [
        {
            "chunk_id": "kvkk-6698-en:p7:c1",
            "doc_id": "kvkk-6698-en",
            "page": 7,
            "text": "Personal data must be deleted when grounds cease.",
            "source_url": "https://www.kvkk.gov.tr/Icerik/6649/Personal-Data-Protection-Law",
        }
    ]


async def test_citations_preserve_metadata_and_default_unknown_page_to_zero() -> None:
    chunks = [
        {
            "chunk_id": "direct:p3:c0",
            "doc_id": "direct",
            "page": 3,
            "text": "Direct URL chunk.",
            "source_url": "https://direct.example.gov.tr/doc",
        },
        {
            "chunk_id": "meta:p5:c0",
            "doc_id": "meta",
            "page": None,
            "text": "Metadata chunk.",
            "metadata": {"source_url": "https://meta.example.gov.tr/doc", "page": 5},
        },
        {
            "chunk_id": "nopage:c0",
            "doc_id": "nopage",
            "page": None,
            "text": "Unknown page chunk.",
        },
    ]
    graph = FakeGraph(
        message_updates=[
            {"retrieve": {"chunks": chunks}},
            {
                "answer": {
                    "answer": "Answer text.",
                    "citations": ["direct:p3:c0", "meta:p5:c0", "nopage:c0", "missing:c9"],
                }
            },
            {"grade": {"grade": "supported"}},
        ]
    )
    tid = str(uuid.uuid4())
    async with _make_client(graph, source_urls={}) as client:
        response = await client.post(f"/threads/{tid}/messages", json={"text": "q"})
    events = _parse_sse(response.text)
    answer_payload = next(payload for name, payload in events if name == "answer")
    assert answer_payload["citations"] == [
        {
            "chunk_id": "direct:p3:c0",
            "doc_id": "direct",
            "page": 3,
            "text": "Direct URL chunk.",
            "source_url": "https://direct.example.gov.tr/doc",
        },
        {
            "chunk_id": "meta:p5:c0",
            "doc_id": "meta",
            "page": 5,
            "text": "Metadata chunk.",
            "source_url": "https://meta.example.gov.tr/doc",
        },
        {
            "chunk_id": "nopage:c0",
            "doc_id": "nopage",
            "page": 0,
            "text": "Unknown page chunk.",
            "source_url": "",
        },
        {
            "chunk_id": "missing:c9",
            "doc_id": "missing:c9",
            "page": 0,
            "text": "",
            "source_url": "",
        },
    ]


async def test_sse_retry_drops_unsupported_answer() -> None:
    graph = FakeGraph(
        message_updates=[
            {"guard": {"guard_label": "ok"}},
            {"router": {"route": "rag"}},
            {"retrieve": {"chunks": []}},
            {"answer": {"answer": "WRONG DRAFT", "citations": []}},
            {"grade": {"grade": "unsupported"}},
            {"rewrite_query": {"query": "better query", "retries": 1}},
            {"retrieve": {"chunks": []}},
            {"answer": {"answer": "CORRECT ANSWER", "citations": []}},
            {"grade": {"grade": "supported"}},
        ]
    )
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        response = await client.post(f"/threads/{tid}/messages", json={"text": "question"})
    events = _parse_sse(response.text)
    answers = [payload["text"] for name, payload in events if name == "answer"]
    assert answers == ["CORRECT ANSWER"]
    assert "WRONG DRAFT" not in response.text


async def test_sse_ungraded_answer_is_never_emitted() -> None:
    graph = FakeGraph(
        message_updates=[
            {"guard": {"guard_label": "ok"}},
            {"answer": {"answer": "UNGRADED TEXT", "citations": []}},
        ]
    )
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        response = await client.post(f"/threads/{tid}/messages", json={"text": "question"})
    events = _parse_sse(response.text)
    assert all(name != "answer" for name, _ in events)
    assert "UNGRADED TEXT" not in response.text
    assert events[-1] == ("done", {})


async def test_sse_tool_agent_answer_emitted() -> None:
    graph = FakeGraph(
        message_updates=[
            {"guard": {"guard_label": "ok"}},
            {"router": {"route": "tool"}},
            {"tool_agent": {"answer": "USD/TRY is 35.10 (TCMB).", "citations": []}},
        ]
    )
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        response = await client.post(f"/threads/{tid}/messages", json={"text": "USD/TRY today?"})
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == ["progress", "progress", "progress", "answer", "done"]
    assert events[3][1]["text"] == "USD/TRY is 35.10 (TCMB)."


async def test_interrupt_and_resume_approve_edit_reject() -> None:
    draft_text = "Dear customer, please review our KVKK retention policy."
    tid = str(uuid.uuid4())
    graph = FakeGraph(
        message_updates=[
            {"guard": {"guard_label": "ok"}},
            {"router": {"route": "draft_email"}},
            {"retrieve": {"chunks": []}},
            {"draft": {"draft": draft_text}},
            {"grade": {"grade": "supported"}},
            {"__interrupt__": (_FakeInterrupt(value={"draft": draft_text}),)},
        ],
        resume_updates=[
            {"approval": {"approval": "approved", "answer": draft_text}},
        ],
        snapshot=_FakeSnapshot(
            values={
                "messages": [HumanMessage(content="Draft an email"), AIMessage(content="Working")]
            },
            tasks=(_FakeTask(interrupts=(_FakeInterrupt(value={"draft": draft_text}),)),),
        ),
    )

    async with _make_client(graph) as client:
        msg_res = await client.post(f"/threads/{tid}/messages", json={"text": "Draft an email"})
        msg_events = _parse_sse(msg_res.text)
        # Draft never appears as an answer event before interrupt.
        assert all(name != "answer" for name, _ in msg_events)
        assert msg_events[-2] == ("interrupt", {"draft": draft_text})
        assert msg_events[-1] == ("done", {})

        state_res = await client.get(f"/threads/{tid}")
        assert state_res.status_code == 200
        assert state_res.json() == {
            "thread_id": tid,
            "messages": [
                {"role": "human", "content": "Draft an email"},
                {"role": "ai", "content": "Working"},
            ],
            "pending_interrupt": {"draft": draft_text},
        }

        approve_res = await client.post(f"/threads/{tid}/resume", json={"action": "approve"})
        assert _parse_sse(approve_res.text) == [
            ("progress", {"node": "approval"}),
            ("answer", {"text": draft_text, "citations": []}),
            ("done", {}),
        ]
        assert isinstance(graph.calls[-1][0], Command)
        assert graph.calls[-1][0].resume == {"action": "approve"}

        graph.resume_updates = [{"approval": {"approval": "edited", "answer": "Updated draft"}}]
        edit_res = await client.post(
            f"/threads/{tid}/resume",
            json={"action": "edit", "text": "Call me at 0532 123 45 67 or a@b.com"},
        )
        assert edit_res.status_code == 200
        resume_cmd = graph.calls[-1][0]
        assert isinstance(resume_cmd, Command)
        assert resume_cmd.resume["action"] == "edit"
        assert "0532 123 45 67" not in resume_cmd.resume["text"]
        assert "a@b.com" not in resume_cmd.resume["text"]
        assert "[PHONE]" in resume_cmd.resume["text"]
        assert "[EMAIL]" in resume_cmd.resume["text"]

        graph.resume_updates = [
            {"approval": {"approval": "rejected", "answer": "Draft discarded."}}
        ]
        reject_res = await client.post(f"/threads/{tid}/resume", json={"action": "reject"})
        assert _parse_sse(reject_res.text) == [
            ("progress", {"node": "approval"}),
            ("answer", {"text": "Draft discarded.", "citations": []}),
            ("done", {}),
        ]
        assert graph.calls[-1][0].resume == {"action": "reject"}


async def test_resume_edit_without_text_returns_422() -> None:
    tid = str(uuid.uuid4())
    async with _make_client(FakeGraph()) as client:
        res = await client.post(f"/threads/{tid}/resume", json={"action": "edit", "text": "   "})
    assert res.status_code == 422


async def test_masked_text_reaches_graph(caplog: pytest.LogCaptureFixture) -> None:
    raw = (
        "TCKN 12345678901, IBAN TR330006100519786457841326, "
        "phone 0532 123 45 67, email user@example.com"
    )
    graph = FakeGraph(message_updates=[{"refuse": {"answer": "Refused.", "citations": []}}])
    tid = str(uuid.uuid4())
    with caplog.at_level("INFO"):
        async with _make_client(graph) as client:
            res = await client.post(f"/threads/{tid}/messages", json={"text": raw})
    assert res.status_code == 200
    assert len(graph.calls) == 1
    turn_input = graph.calls[0][0]
    sent_content = turn_input["messages"][0].content
    for leaked in (
        "12345678901",
        "TR330006100519786457841326",
        "0532 123 45 67",
        "user@example.com",
    ):
        assert leaked not in sent_content
        assert leaked not in caplog.text
    for token in ("[TCKN]", "[IBAN]", "[PHONE]", "[EMAIL]"):
        assert token in sent_content
    # Per-turn reset keys are populated by new_turn_input.
    assert turn_input["retries"] == 0
    assert turn_input["chunks"] == []
    assert turn_input["answer"] is None


@pytest.mark.parametrize(
    ("exc", "expected_fragment"),
    [
        (ModelBusy("provider 429 raw detail"), "busy"),
        (QuotaExhausted("model quota raw detail"), QUOTA_EXHAUSTED_MESSAGE),
        (RuntimeError("secret stack detail 0532 123 45 67"), "unexpected error"),
    ],
)
async def test_stream_errors_never_leak_exception_text(
    exc: Exception, expected_fragment: str
) -> None:
    graph = FakeGraph(error=exc)
    tid = str(uuid.uuid4())
    async with _make_client(graph) as client:
        res = await client.post(f"/threads/{tid}/messages", json={"text": "hello"})
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert len(events) == 1
    assert events[0][0] == "error"
    msg = events[0][1]["message"]
    assert expected_fragment.lower() in msg.lower()
    assert str(exc) not in msg


async def test_get_empty_thread() -> None:
    tid = str(uuid.uuid4())
    async with _make_client(FakeGraph()) as client:
        res = await client.get(f"/threads/{tid}")
    assert res.status_code == 200
    assert res.json() == {"thread_id": tid, "messages": [], "pending_interrupt": None}


def test_parse_rate_limit_valid_and_invalid() -> None:
    assert parse_rate_limit("20/minute") == (20, 60.0)
    assert parse_rate_limit("5/10seconds") == (5, 10.0)
    assert parse_rate_limit("100/hour") == (100, 3600.0)
    for bad in ("", "0/minute", "abc", "10/week"):
        with pytest.raises(ValueError):
            parse_rate_limit(bad)


async def test_rolling_window_limiter_basic() -> None:
    limiter = RollingWindowLimiter(2, 60.0)
    assert await limiter.check("ip1") == (True, 0)
    assert await limiter.check("ip1") == (True, 0)
    allowed, retry_after = await limiter.check("ip1")
    assert allowed is False
    assert retry_after >= 1
    assert await limiter.check("ip2") == (True, 0)


class _RecordingTransport:
    """Minimal asyncio transport double for driving Uvicorn RequestResponseCycle."""

    def __init__(self) -> None:
        self.written = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.written.extend(data)

    def close(self) -> None:
        self.closed = True


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.formatted: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.formatted.append(self.format(record))


async def _run_through_uvicorn(
    api: FastAPI, path: str, *, method: str = "GET"
) -> tuple[bytes, list[logging.LogRecord], list[str], bool]:
    """Run one HTTP request through Uvicorn's real RequestResponseCycle.run_asgi."""
    uvicorn_logger = logging.getLogger("uvicorn.error")
    access_logger = logging.getLogger("uvicorn.access")
    handler = _ListLogHandler()
    uvicorn_logger.addHandler(handler)
    old_level = uvicorn_logger.level
    uvicorn_logger.setLevel(logging.DEBUG)

    conn = h11.Connection(h11.SERVER)
    raw_request = f"{method} {path} HTTP/1.1\r\nHost: testserver\r\n\r\n".encode("ascii")
    conn.receive_data(raw_request)
    event = conn.next_event()
    assert isinstance(event, h11.Request)

    transport = _RecordingTransport()
    flow = FlowControl(transport)  # type: ignore[arg-type]
    scope: Any = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    cycle = RequestResponseCycle(
        scope=scope,
        conn=conn,
        transport=transport,  # type: ignore[arg-type]
        flow=flow,
        logger=uvicorn_logger,
        access_logger=access_logger,
        access_log=False,
        default_headers=[],
        message_event=asyncio.Event(),
        on_response=lambda: None,
    )
    try:
        await cycle.run_asgi(api)
    finally:
        uvicorn_logger.removeHandler(handler)
        uvicorn_logger.setLevel(old_level)
    return bytes(transport.written), handler.records, handler.formatted, transport.closed


async def test_unhandled_exception_sanitized_in_middleware_and_uvicorn_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = "SECRET-SENTINEL-123"
    api = create_app(
        settings=_test_settings(),
        graph=FakeGraph(),
        db_checker=_db_ok,
        daily_budget=MemoryDailyCounter(),
    )

    @api.get("/boom")
    async def _boom() -> dict[str, str]:
        raise RuntimeError(sentinel)

    # 1. TestClient with raise_server_exceptions=True proves Starlette does not re-raise.
    with caplog.at_level(logging.DEBUG), TestClient(api, raise_server_exceptions=True) as client:
        res = client.get("/boom")
    assert res.status_code == 500
    assert res.json() == {"message": "Internal server error."}
    assert sentinel not in res.text
    rid = res.headers.get("x-request-id")
    assert rid is not None and uuid.UUID(rid).version == 4
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("referrer-policy") == "no-referrer"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("cache-control") == "no-store"

    # 2. Verify structured JSON log record uses allow-listed fields only.
    formatter = JsonFormatter()
    error_records = [
        r for r in caplog.records if r.name == "bank_compliance.api" and r.levelno >= logging.ERROR
    ]
    assert len(error_records) == 1
    json_payload = json.loads(formatter.format(error_records[0]))
    assert json_payload["node"] == "api"
    assert json_payload["event"] == "provider_error"
    assert json_payload["error"] == "RuntimeError"
    assert json_payload["request_id"] == rid
    assert sentinel not in caplog.text
    assert sentinel not in json.dumps(json_payload)

    # 3. Real Uvicorn RequestResponseCycle logs nothing to uvicorn.error and leaks no sentinel.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        raw_http, uv_records, uv_formatted, closed = await _run_through_uvicorn(api, "/boom")
    assert raw_http.startswith(b"HTTP/1.1 500 ")
    assert b'"message": "Internal server error."' in raw_http
    assert sentinel.encode("utf-8") not in raw_http
    assert uv_records == []
    assert uv_formatted == []
    assert sentinel not in caplog.text
    assert closed is False


async def test_unhandled_exception_after_stream_start_closes_cleanly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = "SECRET-SENTINEL-123"
    api = create_app(
        settings=_test_settings(),
        graph=FakeGraph(),
        db_checker=_db_ok,
        daily_budget=MemoryDailyCounter(),
    )

    class _CustomSecretError(Exception):
        pass

    @api.get("/boom-stream")
    async def _boom_stream() -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            yield b"partial"
            raise _CustomSecretError(sentinel)

        return StreamingResponse(_gen(), media_type="text/plain")

    with caplog.at_level(logging.DEBUG):
        raw_http, uv_records, uv_formatted, _closed = await _run_through_uvicorn(
            api, "/boom-stream"
        )
    assert raw_http.startswith(b"HTTP/1.1 200 ")
    assert b"partial" in raw_http
    assert raw_http.endswith(b"\r\n0\r\n\r\n")
    assert sentinel.encode("utf-8") not in raw_http
    assert uv_records == []
    assert uv_formatted == []
    assert sentinel not in caplog.text

    formatter = JsonFormatter()
    error_records = [
        r for r in caplog.records if r.name == "bank_compliance.api" and r.levelno >= logging.ERROR
    ]
    assert len(error_records) == 1
    json_payload = json.loads(formatter.format(error_records[0]))
    assert json_payload["node"] == "api"
    assert json_payload["event"] == "provider_error"
    # Non-allow-listed class names are redacted to "invalid" by app.logging.JsonFormatter.
    assert json_payload["error"] == "invalid"
    assert uuid.UUID(json_payload["request_id"]).version == 4
    assert sentinel not in json.dumps(json_payload)


async def test_lifespan_wires_saver_lazy_mcp_and_shutdown_order(
    full_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    seen_conn_string: list[str] = []
    seen_mcp: list[Any] = []
    seen_checkpointer: list[Any] = []
    fake_saver = InMemorySaver()

    class _FakeMcpTools:
        def __init__(self) -> None:
            events.append("mcp_init")
            self.started = False
            self.closed = False

        async def get(self) -> list[Any]:
            self.started = True
            events.append("mcp_get")
            return []

        async def open(self) -> list[Any]:
            return await self.get()

        async def close(self) -> None:
            self.closed = True
            events.append("mcp_close")

    @asynccontextmanager
    async def _fake_async_postgres_saver(conn_string: str) -> AsyncIterator[Any]:
        seen_conn_string.append(conn_string)
        events.append("saver_enter")
        try:
            yield fake_saver
        finally:
            events.append("saver_exit")

    class _FakePool:
        closed = False

        async def close(self) -> None:
            self.closed = True
            events.append("pool_close")

    fake_pool = _FakePool()

    def _fake_build_deps(settings: Settings, mcp: Any = None) -> Any:
        _ = settings
        events.append("build_deps")
        seen_mcp.append(mcp)
        return make_deps(FakeLlm(), FakeStore(), mcp=mcp)

    def _fake_build_graph(deps: Any, checkpointer: Any = None) -> Any:
        events.append("build_graph")
        seen_checkpointer.append(checkpointer)
        assert deps.mcp is seen_mcp[0]
        return FakeGraph()

    monkeypatch.setattr(api_main, "McpTools", _FakeMcpTools)
    monkeypatch.setattr(api_main, "async_postgres_saver", _fake_async_postgres_saver)
    monkeypatch.setattr(api_main, "build_deps", _fake_build_deps)
    monkeypatch.setattr(api_main, "build_graph", _fake_build_graph)
    monkeypatch.setattr(
        api_main,
        "_build_default_daily_budget",
        lambda settings: (MemoryDailyCounter(), fake_pool),
    )

    settings = _test_settings()
    api = create_app(settings=settings, db_checker=_db_ok)
    async with api.router.lifespan_context(api):
        assert seen_conn_string == [settings.database_url_psycopg]
        assert seen_checkpointer == [fake_saver]
        assert len(seen_mcp) == 1
        assert seen_mcp[0].started is False
        assert "mcp_get" not in events
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://testserver"
        ) as client:
            health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "db": True}

    assert events.index("mcp_close") < events.index("saver_exit") < events.index("pool_close")


async def test_lifespan_degrades_gracefully_when_db_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_detail = "postgresql://user:supersecret@db.internal:5432/agent"
    mcp_closed = False

    class _FakeMcpTools:
        async def close(self) -> None:
            nonlocal mcp_closed
            mcp_closed = True

    @asynccontextmanager
    async def _failing_saver(conn_string: str) -> AsyncIterator[Any]:
        _ = conn_string
        raise ConnectionRefusedError(secret_detail)
        yield  # pragma: no cover

    monkeypatch.setattr(api_main, "McpTools", _FakeMcpTools)
    monkeypatch.setattr(api_main, "async_postgres_saver", _failing_saver)

    api = create_app(
        settings=_test_settings(),
        db_checker=_db_ok,
        daily_budget=MemoryDailyCounter(),
    )
    tid = str(uuid.uuid4())
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://testserver"
        ) as client,
    ):
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "db": False}

        for resp in (
            await client.post("/threads"),
            await client.post(f"/threads/{tid}/messages", json={"text": "hello"}),
            await client.post(f"/threads/{tid}/resume", json={"action": "approve"}),
            await client.get(f"/threads/{tid}"),
        ):
            assert resp.status_code == 503
            body = resp.json()
            assert set(body.keys()) == {"message"}
            assert isinstance(body["message"], str) and body["message"]
            assert secret_detail not in resp.text

    assert mcp_closed is True


async def test_lifespan_accepts_injected_checkpointer(
    full_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver_called = False

    @asynccontextmanager
    async def _unexpected_saver(conn_string: str) -> AsyncIterator[Any]:
        nonlocal saver_called
        _ = conn_string
        saver_called = True
        yield InMemorySaver()

    class _FakeMcpTools:
        async def close(self) -> None:
            return None

    def _fake_build_deps(settings: Settings, mcp: Any = None) -> Any:
        _ = settings
        return make_deps(FakeLlm(), FakeStore(), mcp=mcp)

    monkeypatch.setattr(api_main, "McpTools", _FakeMcpTools)
    monkeypatch.setattr(api_main, "async_postgres_saver", _unexpected_saver)
    monkeypatch.setattr(api_main, "build_deps", _fake_build_deps)

    api = create_app(
        settings=_test_settings(),
        checkpointer=InMemorySaver(),
        db_checker=_db_ok,
        daily_budget=MemoryDailyCounter(),
    )
    tid = str(uuid.uuid4())
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://testserver"
        ) as client,
    ):
        assert (await client.get("/health")).json() == {"status": "ok", "db": True}
        assert (await client.get(f"/threads/{tid}")).status_code == 200
    assert saver_called is False


def _draft_real_llm(draft_text: str) -> FakeLlm:
    return FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="draft_email", language="tr", query="taslak"),
            ai(draft_text),
            GradeOutput(grade="supported"),
        ]
    )


async def test_real_graph_draft_email_interrupt_and_resume_through_api(
    full_env: None,
) -> None:
    draft_text = "Sayın müşteri, talebiniz işleme alınmıştır."

    for action in ("approve", "edit", "reject"):
        llm = _draft_real_llm(draft_text)
        real_graph = build_graph(make_deps(llm, FakeStore()), checkpointer=InMemorySaver())
        tid = str(uuid.uuid4())

        async with _make_client(real_graph) as client:  # type: ignore[arg-type]
            msg_res = await client.post(
                f"/threads/{tid}/messages",
                json={"text": "Bana e-posta taslağı yaz, telefonum 0532 111 22 33"},
            )
            assert msg_res.status_code == 200
            msg_events = _parse_sse(msg_res.text)
            assert [name for name, _ in msg_events] == [
                "progress",
                "progress",
                "progress",
                "progress",
                "progress",
                "interrupt",
                "done",
            ]
            assert [payload["node"] for name, payload in msg_events if name == "progress"] == [
                "guard",
                "router",
                "retrieve",
                "draft",
                "grade",
            ]
            assert all(name != "answer" for name, _ in msg_events)
            assert msg_events[-2] == ("interrupt", {"draft": draft_text})
            assert "0532 111 22 33" not in msg_res.text

            state_res = await client.get(f"/threads/{tid}")
            assert state_res.status_code == 200
            state_json = state_res.json()
            assert state_json["pending_interrupt"] == {"draft": draft_text}
            assert "0532 111 22 33" not in json.dumps(state_json)
            assert "[PHONE]" in state_json["messages"][0]["content"]

            if action == "approve":
                resume_body: dict[str, Any] = {"action": "approve"}
                expected_text = draft_text
            elif action == "edit":
                resume_body = {
                    "action": "edit",
                    "text": "Güncel taslak: 0532 999 88 77 ve test@example.com",
                }
                expected_text = "Güncel taslak: [PHONE] ve [EMAIL]"
            else:
                resume_body = {"action": "reject"}
                expected_text = REFUSALS["draft_rejected"]["tr"]

            resume_res = await client.post(f"/threads/{tid}/resume", json=resume_body)
            assert resume_res.status_code == 200
            resume_events = _parse_sse(resume_res.text)
            assert resume_events == [
                ("progress", {"node": "approval"}),
                ("answer", {"text": expected_text, "citations": []}),
                ("done", {}),
            ]
            assert "0532 999 88 77" not in resume_res.text
            assert "test@example.com" not in resume_res.text

        final_snapshot = await real_graph.aget_state({"configurable": {"thread_id": tid}})
        assert final_snapshot.values["answer"] == expected_text
        assert "0532 999 88 77" not in repr(final_snapshot.values)
        assert "test@example.com" not in repr(final_snapshot.values)


async def test_real_graph_rag_turn_emits_citations_with_url_and_page(full_env: None) -> None:
    doc = Document(
        page_content="Personal data must be deleted when grounds cease.",
        metadata={
            "chunk_id": "kvkk-6698-en:p7:c1",
            "doc_id": "kvkk-6698-en",
            "page": 7,
            "heading": "Article 7",
            "source_url": "https://www.kvkk.gov.tr/Icerik/6649/Personal-Data-Protection-Law",
        },
    )
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="en"),
            RouterOutput(route="rag", language="en", query="delete personal data"),
            ai("Delete data when grounds cease [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    real_graph = build_graph(
        make_deps(llm, FakeStore([(doc, 0.92)])),
        checkpointer=InMemorySaver(),
    )
    tid = str(uuid.uuid4())
    async with _make_client(real_graph) as client:  # type: ignore[arg-type]
        response = await client.post(
            f"/threads/{tid}/messages",
            json={"text": "When must personal data be deleted?", "language": "en"},
        )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    answer_payload = next(payload for name, payload in events if name == "answer")
    assert answer_payload["text"] == "Delete data when grounds cease [kvkk-6698-en p.7]."
    assert answer_payload["citations"] == [
        {
            "chunk_id": "kvkk-6698-en:p7:c1",
            "doc_id": "kvkk-6698-en",
            "page": 7,
            "text": "Personal data must be deleted when grounds cease.",
            "source_url": "https://www.kvkk.gov.tr/Icerik/6649/Personal-Data-Protection-Law",
        }
    ]


async def test_real_graph_tool_turn_with_fake_mcp_tools(full_env: None) -> None:
    @tool
    def fake_get_exchange_rate(base: str, quote: str) -> dict[str, Any]:
        """Return a fixed exchange rate without network access."""
        _ = (base, quote)
        return {"rate": 42.2, "date": "2026-12-23", "source": "tcmb"}

    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="tool", language="tr", query="usd try kuru"),
        ],
        tool_results=[
            tool_call("fake_get_exchange_rate", {"base": "USD", "quote": "TRY"}),
            AIMessage(content="USD/TRY: 42.20 (2026-12-23, tcmb)"),
        ],
    )
    real_graph = build_graph(
        make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate]),
        checkpointer=InMemorySaver(),
    )
    tid = str(uuid.uuid4())
    async with _make_client(real_graph) as client:  # type: ignore[arg-type]
        response = await client.post(
            f"/threads/{tid}/messages",
            json={"text": "USD/TRY kuru kaç?"},
        )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert events == [
        ("progress", {"node": "guard"}),
        ("progress", {"node": "router"}),
        ("progress", {"node": "tool_agent"}),
        ("answer", {"text": "USD/TRY: 42.20 (2026-12-23, tcmb)", "citations": []}),
        ("done", {}),
    ]
    assert llm.tool_calls == [
        ("smart", ["fake_get_exchange_rate"]),
        ("smart", ["fake_get_exchange_rate"]),
    ]


def test_extract_interrupt_payload_handles_none_draft() -> None:
    assert api_main._extract_interrupt_payload((_FakeInterrupt(value={"draft": None}),)) == {
        "draft": ""
    }
