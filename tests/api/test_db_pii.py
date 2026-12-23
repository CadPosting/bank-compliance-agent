"""End-to-end API PII persistence test against local Docker Postgres (TDD 1.4).

Skipped by default; run with ``pytest --run-db -m db tests/api``. Creates a
throwaway schema with ``search_path`` pinned via connection options so shared
checkpoint tables are never touched, and drops the schema in ``finally``.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any
from urllib.parse import quote

import httpx
import psycopg
import pytest

import app.api.main as api_main
from app.api.main import create_app
from app.config import Settings
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import GuardOutput
from app.graph.nodes.router import RouterOutput
from app.llm import MemoryDailyCounter
from tests.graph.fakes import FakeLlm, FakeStore, ai, make_deps

_CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")

_FAKE_TCKN_VARIANTS = (
    "12345678950",
    "123 456 789 50",
    "123-456-789-50",
    "123.456.789.50",
    "123 45 67 89 50",
    "123-45-67-89-50",
    "123.45.67.89.50",
)

_FAKE_PHONE_MSG_VARIANTS = (
    "0532 123 45 67",
    "05321234567",
    "5321234567",
    "532 123 45 67",
    "0532.123.45.67",
    "0532-123-45-67",
    "0532 123 4567",
    "0532-123-4567",
    "0532.123.4567",
)

_FAKE_PHONE_EDIT_VARIANTS = (
    "0533 222 33 44",
    "05332223344",
    "5332223344",
    "533 222 33 44",
    "0533.222.33.44",
    "0533-222-33-44",
    "0533 222 3344",
    "0533-222-3344",
    "0533.222.3344",
)


def _base_url() -> str:
    """Return the configured Postgres URL pinned to IPv4 loopback."""
    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    return url.replace("@localhost:", "@127.0.0.1:")


def _conn_string(base_url: str, schema: str) -> str:
    """Return ``base_url`` with ``search_path`` pinned to ``schema``."""
    root, _, query = base_url.partition("?")
    extra = f"&{query}" if query else ""
    return f"{root}?options={quote(f'-c search_path={schema}')}{extra}"


def _cell_to_text(value: Any) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return raw.decode("utf-8", errors="replace")
    return repr(value)


def _read_checkpoint_tables(base_url: str, schema: str) -> dict[str, tuple[int, str]]:
    """Read all three LangGraph checkpoint tables as text from ``schema``."""
    conn_string = _conn_string(base_url, schema)
    dumps: dict[str, tuple[int, str]] = {}
    with psycopg.connect(conn_string) as conn:
        for table in _CHECKPOINT_TABLES:
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
            text = "\n".join(" | ".join(_cell_to_text(cell) for cell in row) for row in rows)
            dumps[table] = (len(rows), text)
    return dumps


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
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


@pytest.mark.db
async def test_api_end_to_end_persists_only_masked_pii_in_postgres(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """POST message + draft_email edit resume leave no raw PII in Postgres tables."""
    base_url = _base_url()
    schema = f"test_{uuid.uuid4().hex[:12]}"
    conn_string = _conn_string(base_url, schema)
    draft_text = "Sayın müşteri, talebiniz işleme alınmıştır."
    edit_text = "Güncel iletişim: 0533 222 33 44"

    # Keep settings isolated from host .env while preserving the target DB URL.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", conn_string)
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="draft_email", language="tr", query="taslak"),
            ai(draft_text),
            GradeOutput(grade="supported"),
        ]
    )

    class _FakeMcpTools:
        async def close(self) -> None:
            return None

    def _fake_build_deps(settings: Settings, mcp: Any = None) -> Any:
        _ = settings
        return make_deps(llm, FakeStore(), mcp=mcp)

    monkeypatch.setattr(api_main, "McpTools", _FakeMcpTools)
    monkeypatch.setattr(api_main, "build_deps", _fake_build_deps)

    settings = Settings(
        _env_file=None,
        google_api_key="test-google-key",
        database_url=conn_string,
        langsmith_api_key="test-langsmith-key",
        langsmith_tracing=False,
        allowed_origins=["https://app.example.com"],
        rate_limit="20/minute",
    )

    with psycopg.connect(base_url) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.commit()

    try:
        api = create_app(
            settings=settings,
            db_checker=_db_ok,
            daily_budget=MemoryDailyCounter(),
            source_urls={},
        )
        tid = str(uuid.uuid4())
        async with (
            api.router.lifespan_context(api),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api),
                base_url="http://testserver",
            ) as client,
        ):
            msg_res = await client.post(
                f"/threads/{tid}/messages",
                json={
                    "text": (
                        "TCKN 12345678950, telefonum 0532 123 45 67. "
                        "Bana bir e-posta taslağı yazar mısın?"
                    )
                },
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
            assert msg_events[-2] == ("interrupt", {"draft": draft_text})

            resume_res = await client.post(
                f"/threads/{tid}/resume",
                json={"action": "edit", "text": edit_text},
            )
            assert resume_res.status_code == 200
            resume_events = _parse_sse(resume_res.text)
            assert resume_events == [
                ("progress", {"node": "approval"}),
                ("answer", {"text": "Güncel iletişim: [PHONE]", "citations": []}),
                ("done", {}),
            ]

        tables = _read_checkpoint_tables(base_url, schema)
        for table in _CHECKPOINT_TABLES:
            row_count, _ = tables[table]
            assert row_count > 0, f"expected rows in {table}"

        all_raw_variants = (
            *_FAKE_TCKN_VARIANTS,
            *_FAKE_PHONE_MSG_VARIANTS,
            *_FAKE_PHONE_EDIT_VARIANTS,
        )
        for table in _CHECKPOINT_TABLES:
            _, text = tables[table]
            for raw in all_raw_variants:
                assert raw not in text, f"raw PII {raw!r} found in {table}"
            compact = re.sub(r"[\s.\-]", "", text)
            for digits in ("12345678950", "5321234567", "5332223344"):
                assert digits not in compact, f"raw digits {digits!r} found in {table}"

        combined = "\n".join(text for _, text in tables.values())
        assert "[TCKN]" in combined
        assert "[PHONE]" in combined
    finally:
        with psycopg.connect(base_url) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            conn.commit()
