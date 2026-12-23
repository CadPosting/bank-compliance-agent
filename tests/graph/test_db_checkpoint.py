"""X-M3-4: the Postgres checkpointer against the local Docker Postgres.

Skipped by default; run with ``pytest --run-db`` (or ``-m db``). Each test
creates a throwaway schema (``test-`` style names only), so the shared
database's real checkpoint tables are never touched, and drops it afterwards.

Covers the M3 Part B spec: a thread survives a process restart, and
checkpoint rows hold no raw personal data — including an ``edit`` resume
whose text carries a phone number (TDD 1.4).
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import psycopg
import pytest
from fakes import FakeLlm, FakeStore, ai, make_deps
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.cli import resume_command
from app.graph.build import build_graph
from app.graph.checkpoint import async_postgres_saver
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import GuardOutput
from app.graph.nodes.router import RouterOutput
from app.graph.state import new_turn_input


def _base_url() -> str:
    # The ``full_env`` fixture points DATABASE_URL at "localhost"; pin it to
    # the IPv4 loopback like tests/unit/test_llm_db.py does, so Docker's
    # port mapping is reached even when localhost resolves to ::1 first.
    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    return url.replace("@localhost:", "@127.0.0.1:")


def _conn_string(schema: str) -> str:
    """The database URL with ``search_path`` pinned to the throwaway schema."""
    root, _, query = _base_url().partition("?")
    extra = f"&{query}" if query else ""
    return f"{root}?options={quote(f'-c search_path={schema}')}{extra}"


@pytest.fixture
def schema() -> Any:
    """A throwaway schema, dropped after the test (even on failure)."""
    name = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(_base_url()) as conn:
        conn.execute(f'CREATE SCHEMA "{name}"')
        conn.commit()
    yield name
    with psycopg.connect(_base_url()) as conn:
        conn.execute(f'DROP SCHEMA "{name}" CASCADE')
        conn.commit()


def _checkpoint_dump(schema: str) -> str:
    """Every checkpoint row of the schema as text, for PII searches.

    All three tables: LangGraph can persist a resume value in
    ``checkpoint_writes`` before the approval node masks it, so checking
    ``checkpoint_blobs`` alone can miss raw personal data.
    """
    with psycopg.connect(_conn_string(schema)) as conn:
        dumps = [
            f"{table}: {conn.execute(f'SELECT * FROM {table}').fetchall()!r}"
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
        ]
    return "\n".join(dumps)


@pytest.mark.db
async def test_a_new_process_continues_the_thread(full_env: None, schema: str) -> None:
    # X-M3-4: the thread survives a process restart, not just a saver
    # reopen. Each turn runs in its own process (``_restart_turn.py``) with
    # the real AsyncPostgresSaver on the throwaway schema. The two turns use
    # distinct scripted answers, so the second process can only print the
    # first one from the restored history — never from its own turn.
    thread = str(uuid.uuid4())
    script = str(Path(__file__).with_name("_restart_turn.py"))

    def run(message: str, answer: str) -> str:
        proc = subprocess.run(
            [sys.executable, script, _conn_string(schema), thread, message, answer],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        return proc.stdout

    first = run("No: 12345678901", "Birinci cevabi [1].")
    assert "ANSWER: Birinci cevabi [sample-tr p.3]." in first
    second = run("Devam ediyor muyuz?", "Ikinci cevabi [1].")
    # The second process sees the first turn: its AI answer (restored from
    # the checkpoint history, distinct from its own answer) and the masked
    # user message are still on the thread.
    assert "ANSWER: Ikinci cevabi [sample-tr p.3]." in second
    assert "HISTORY: Birinci cevabi [sample-tr p.3]." in second
    assert "HISTORY: Devam ediyor muyuz?" in second
    assert "No: [TCKN]" in second
    # The raw TCKN never reached the checkpoint rows (TDD 1.4).
    assert "12345678901" not in _checkpoint_dump(schema)


@pytest.mark.db
async def test_edit_resume_with_a_phone_leaves_no_raw_pii(full_env: None, schema: str) -> None:
    conn_string = _conn_string(schema)
    thread = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread}}
    draft_text = "Sayın müşteri, talebiniz işleme alınmıştır."
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="draft_email", language="tr", query="taslak"),
            ai(draft_text),
            GradeOutput(grade="supported"),
        ]
    )
    async with async_postgres_saver(conn_string) as saver:
        graph = build_graph(make_deps(llm, FakeStore()), checkpointer=saver)
        state = await graph.ainvoke(
            new_turn_input("Bana bir e-posta taslağı yazar mısın?", "tr"), config=config
        )
        assert "__interrupt__" in state
        # The resume text carries a raw phone number; the CLI's resume helper
        # masks it before the Command (TDD 1.4), so LangGraph can never
        # persist the raw value — not even in checkpoint_writes.
        final = await graph.ainvoke(
            resume_command("edit", "Telefonum: 0532 111 22 33"),
            config=config,
        )
    assert final["approval"] == "edited"
    assert "[PHONE]" in final["answer"]
    dump = _checkpoint_dump(schema)
    # Every format of the raw phone is gone; the masked token is what stays.
    for raw in ("0532 111 22 33", "05321112233", "0532.111.22.33", "0532-111-22-33"):
        assert raw not in dump
    assert "[PHONE]" in dump


@pytest.mark.db
async def test_approval_survives_a_process_restart(full_env: None, schema: str) -> None:
    # PS-2: the approval interrupt survives a restart. Process 1 runs a
    # draft_email turn to the interrupt and exits; process 2 opens the same
    # thread, sees the pending interrupt in the restored state, resumes with
    # approve and gets the final approved text.
    thread = str(uuid.uuid4())
    script = str(Path(__file__).with_name("_restart_approval.py"))

    def run(mode: str) -> str:
        proc = subprocess.run(
            [sys.executable, script, _conn_string(schema), thread, mode],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        return proc.stdout

    first = run("draft")
    assert "INTERRUPT: Sayın müşteri" in first
    second = run("resume")
    # The pending interrupt is visible in the restored state: the graph is
    # paused at ``approval`` and the interrupt carries the draft. The draft is
    # read out of the restored snapshot's interrupts, not out of the final
    # answer, which holds the same text either way.
    assert "NEXT: ('approval',)" in second
    assert "RESTORED-DRAFT: Sayın müşteri, talebiniz işleme alınmıştır." in second
    # Resuming with approve in the fresh process completes the turn.
    assert "APPROVAL: approved" in second
    assert "ANSWER: Sayın müşteri, talebiniz işleme alınmıştır." in second


@pytest.mark.db
async def test_async_factory_builds_an_async_saver_with_tables(schema: str) -> None:
    # Construction check for the M5 API factory: entering the factory yields
    # an AsyncPostgresSaver and setup() has created the checkpoint tables.
    async with async_postgres_saver(_conn_string(schema)) as saver:
        assert isinstance(saver, AsyncPostgresSaver)
        with psycopg.connect(_conn_string(schema)) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT tablename FROM pg_tables WHERE schemaname = %s", (schema,)
                ).fetchall()
            }
    assert "checkpoints" in tables
    assert "checkpoint_blobs" in tables
