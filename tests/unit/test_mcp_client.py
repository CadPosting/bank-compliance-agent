"""``McpTools`` tests (M3 Part A + review fixes): lazy, owned, one child.

The ``mcp``-marked tests start the real ``mcp_servers/rates/server.py``
child over stdio, load its tools and keep ONE session open. HTTP stays
offline: the child gets ``RATES_MOCK_HTTP=1`` and answers from its canned
feed, whose USD selling rate steps up 0.5 per fetch — so a repeated call
that returns the same rate proves the server's cache, and a rate that steps
up proves a refetch after cache expiry. The ``mcp``-marked round-3 tests
also check that concurrent ``get()`` calls share ONE owner task (one child)
and that ``close()`` works from a different task than the one that opened
the session (the owner task does the exiting).

The unmarked tests cover the startup-failure path without a child: a
failure closes the exit stack and stays retryable.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from app.mcp_client import MOCK_HTTP_ENV, McpTools
from mcp_servers.rates.server import TTL_ENV


def _process_gone(pid: int, timeout: float = 5.0) -> bool:
    """True once ``pid`` no longer exists (polls until the timeout)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


async def _call_rate(tools: list[Any], base: str = "USD") -> dict[str, object]:
    """One tool call; returns the parsed JSON result of the MCP content."""
    result = await tools[0].ainvoke({"base": base, "quote": "TRY"})
    block = result[0] if isinstance(result, list) else result
    text = block["text"] if isinstance(block, dict) else str(block)
    parsed: dict[str, object] = json.loads(text)
    return parsed


@pytest.mark.mcp
async def test_one_session_serves_repeated_calls_from_the_cache() -> None:
    async with McpTools(env={MOCK_HTTP_ENV: "1"}) as mcp:
        tools = await mcp.get()
        assert [tool.name for tool in tools] == ["get_exchange_rate"]
        # The first call fetches the canned feed (USD selling 42.2); the
        # second must be a cache hit, so the rate must not step up to 42.7.
        first = await _call_rate(tools)
        second = await _call_rate(tools)
        assert first == {"rate": 42.2, "date": "23.12.2026", "source": "tcmb"}
        assert second == first


@pytest.mark.mcp
async def test_cache_expiry_refetches_and_the_rate_steps_up() -> None:
    # TTL 0 in mock mode: every call re-fetches, so the canned feed's
    # per-fetch step is visible — proof the cache expired and refetched.
    env = {MOCK_HTTP_ENV: "1", TTL_ENV: "0"}
    async with McpTools(env=env) as mcp:
        first = await _call_rate(await mcp.get())
        second = await _call_rate(await mcp.get())
        assert first["rate"] == 42.2
        assert second["rate"] == 42.7


@pytest.mark.mcp
async def test_close_terminates_the_session_and_is_idempotent() -> None:
    mcp = McpTools(env={MOCK_HTTP_ENV: "1"})
    await mcp.get()
    assert mcp.tools  # the session is open and holds the tool
    await mcp.close()
    await mcp.close()  # idempotent
    with pytest.raises(RuntimeError):
        _ = mcp.tools
    # M3 Part A round-2: after close the object is "not started" again, so
    # a later call starts a fresh child instead of failing.
    tools = await mcp.get()
    assert [tool.name for tool in tools] == ["get_exchange_rate"]
    await mcp.close()


@pytest.mark.mcp
async def test_five_concurrent_gets_start_one_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M3 Part A round-3: concurrent first calls share ONE owner task, so
    # ONE real child process starts and every caller gets the same tools.
    # The counter wraps the real create_session; the child is real.
    import langchain_mcp_adapters.sessions as sessions_mod

    real_create_session = sessions_mod.create_session
    started = 0

    def counting_create_session(connection: Any) -> Any:
        nonlocal started
        started += 1
        return real_create_session(connection)

    monkeypatch.setattr(sessions_mod, "create_session", counting_create_session)
    mcp = McpTools(env={MOCK_HTTP_ENV: "1"})
    results = await asyncio.gather(*(mcp.get() for _ in range(5)))
    assert started == 1  # one owner task, one child process
    assert all(result is results[0] for result in results)
    await mcp.close()


@pytest.mark.mcp
async def test_close_from_another_task_exits_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M3 Part A round-3: the session used to be entered in the graph node's
    # task and closed in the CLI's task, which raised "Attempted to exit
    # cancel scope in a different task than it was entered in". The owner
    # task now does the exiting: open in one task, close from another, no
    # RuntimeError, and the child process is gone afterwards.
    import app.mcp_client as mcp_client

    pid_file = tmp_path / "rates.pid"
    real_server = mcp_client.SERVER_PATH
    wrapper = tmp_path / "rates_wrapper.py"
    wrapper.write_text(
        "import os, runpy\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        f"runpy.run_path({str(real_server)!r}, run_name='__main__')\n"
    )
    monkeypatch.setattr(mcp_client, "SERVER_PATH", wrapper)

    mcp = McpTools(env={MOCK_HTTP_ENV: "1"})

    async def open_in_another_task() -> list[Any]:
        return await mcp.get()  # the owner task starts inside THIS task

    tools = await asyncio.create_task(open_in_another_task())
    assert [tool.name for tool in tools] == ["get_exchange_rate"]
    pid = int(pid_file.read_text())  # the child wrote its pid on startup

    await mcp.close()  # closed from the main (CLI-owner) task
    assert _process_gone(pid)  # the owner task terminated the child


async def test_startup_failure_closes_the_stack_and_stays_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M3 Part A round-2: a failure during tool discovery used to leave the
    # exit stack (and the child) open. Now the stack closes, the error
    # reaches the caller, and a later call can start again.
    import langchain_mcp_adapters.sessions as sessions_mod
    import langchain_mcp_adapters.tools as tools_mod

    closed: list[str] = []

    class FakeSession:
        async def initialize(self) -> None:
            return None

    @asynccontextmanager
    async def fake_create_session(connection: Any) -> Any:
        session = FakeSession()
        try:
            yield session
        finally:
            closed.append(str(connection["command"]))

    async def failing_load(session: Any) -> list[Any]:
        raise OSError("tool discovery failed")

    monkeypatch.setattr(sessions_mod, "create_session", fake_create_session)
    monkeypatch.setattr(tools_mod, "load_mcp_tools", failing_load)

    mcp = McpTools()
    with pytest.raises(OSError):
        await mcp.get()
    assert closed  # the exit stack closed the session on the failure path
    with pytest.raises(RuntimeError):
        _ = mcp.tools  # state stays "not started"

    async def ok_load(session: Any) -> list[Any]:
        return ["tool"]

    monkeypatch.setattr(tools_mod, "load_mcp_tools", ok_load)
    assert await mcp.get() == ["tool"]  # a later call retries and succeeds
    await mcp.close()


async def test_cancelled_waiter_keeps_owner_so_close_still_stops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Codex M3-A round 4: cancelling get() mid-startup must not drop the
    # owner task, or close() could never stop the child.
    import langchain_mcp_adapters.sessions as sessions_mod

    started = asyncio.Event()
    release = asyncio.Event()
    exited: list[bool] = []

    @asynccontextmanager
    async def slow_session(connection: Any) -> Any:
        started.set()
        try:
            await release.wait()
            yield object()
        finally:
            exited.append(True)

    monkeypatch.setattr(sessions_mod, "create_session", slow_session)
    mcp = McpTools()
    waiter = asyncio.create_task(mcp.get())
    await started.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert mcp._task is not None and not mcp._task.done()
    started_close = time.monotonic()
    await asyncio.wait_for(mcp.close(), 5)
    assert time.monotonic() - started_close < 1  # close stops it, no timeout needed
    assert exited == [True]


async def test_close_right_after_get_fails_the_waiter_instead_of_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Codex M3-A round 5: close() before the owner even runs must not leave
    # a get() waiter hanging forever.
    import langchain_mcp_adapters.sessions as sessions_mod

    @asynccontextmanager
    async def never(connection: Any) -> Any:
        await asyncio.Event().wait()
        yield object()

    monkeypatch.setattr(sessions_mod, "create_session", never)
    mcp = McpTools()
    waiter = asyncio.create_task(mcp.get())
    await asyncio.sleep(0)  # get() has created the owner; it may not have run yet
    await asyncio.wait_for(mcp.close(), 2)
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(waiter, 2)
