"""One owned rates MCP server session and its LangChain tools (M3 Part A).

The server (:mod:`mcp_servers.rates.server`) runs as a child process over
stdio and caches its last good rate for one hour in its own memory. A fresh
process per tool call threw that cache away, so production never saw it
(M3 Part A review): :class:`McpTools` starts ONE child process and ONE
``ClientSession``, loads the tools from that session and keeps both open
until :meth:`~McpTools.close`.

The session is lazy and owned by one dedicated task (M3 Part A round-3
review): :meth:`McpTools.get` starts the owner task on first use; that
task enters the session, initializes it, loads the tools, waits for a
shutdown signal and exits the session IN THE SAME TASK. Entering the
session in the graph node's task and closing it in the caller's task
raised ``RuntimeError: Attempted to exit cancel scope in a different task
than it was entered in``. Callers only set the shutdown signal;
:meth:`~McpTools.close` signals and awaits the owner task. A startup
failure resets the object, so a later call can retry. The CLI and the API
own one :class:`McpTools` per process and close it on shutdown. There is
no process-wide fallback: without an owned session, ``tool_agent`` answers
with the tool-error text.

TODO(M5 wiring): ``app/api`` owns one :class:`McpTools` in its lifespan,
passes it into ``Deps`` and closes it on shutdown.

Graph tests inject fake tools through ``Deps.mcp_tools`` and never start a
process; the ``mcp``-marked tests start the real one with mocked HTTP.
"""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Any

from app.logging import get_logger

_logger = get_logger("mcp")

#: The rates server script, next to the ``app`` package in the repo root.
SERVER_PATH = Path(__file__).resolve().parents[1] / "mcp_servers" / "rates" / "server.py"

#: The environment flag the server reads to mock its HTTP (M3 spec Part A).
MOCK_HTTP_ENV = "RATES_MOCK_HTTP"


class McpTools:
    """One MCP server child process and session, owned by a dedicated task.

    :meth:`get` creates the owner task on first use. The owner task
    (:meth:`_own`) starts the child, opens the session, loads the tools,
    resolves the waiters and waits for :attr:`_stop`; it exits the session
    in that same task (M3 Part A round-3 review), so the cancel scope is
    never left in a different task than it was entered in. Concurrent
    first calls share ONE owner task; a startup failure resets the object
    so a later call can retry. ``env`` is merged over the child's
    inherited environment. The session (and with it the server's in-memory
    rate cache) lives until :meth:`close`, which signals the owner task,
    awaits it and is idempotent.

    Use as an async context manager::

        async with McpTools(env={MOCK_HTTP_ENV: "1"}) as mcp:
            tools = await mcp.get()
    """

    def __init__(self, *, env: dict[str, str] | None = None) -> None:
        self._env = env
        self._lock = asyncio.Lock()
        self._ready: asyncio.Future[list[Any]] | None = None
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def tools(self) -> list[Any]:
        """The LangChain tools of the open session.

        Raises ``RuntimeError`` when the session is not open.
        """
        ready = self._ready
        if ready is None or not ready.done() or ready.cancelled():
            raise RuntimeError("McpTools is not open; call get() first")
        return ready.result()

    async def get(self) -> list[Any]:
        """The session's tools, starting the owner task on first use.

        Under the lock, so concurrent first calls start ONE owner task.
        The call awaits the owner task's future through a shield; a
        startup failure resets the object (unless a later call already
        restarted it) and re-raises, so a later call can retry.
        """
        async with self._lock:
            if self._ready is None:
                self._ready = asyncio.get_running_loop().create_future()
                self._task = asyncio.create_task(self._own())
            ready = self._ready
        try:
            return await asyncio.shield(ready)
        except asyncio.CancelledError:
            # Only this waiter was cancelled; the shielded owner keeps
            # running, so keep the reference and let close() stop it.
            raise
        except BaseException:
            # Startup itself failed: the owner task has exited, so reset to
            # allow a later retry.
            async with self._lock:
                if self._ready is ready:  # nobody restarted it since
                    self._task = None
                    self._ready = None
            raise

    async def open(self) -> list[Any]:
        """Start the child, session and tools once (alias of :meth:`get`)."""
        return await self.get()

    async def _own(self) -> None:
        """The owner task: ALL session entry and exit happens in here.

        Enters the stdio child, the session and the exit stack, loads the
        tools, resolves :attr:`_ready`, then waits for :attr:`_stop`. When
        the stop signal arrives (or startup fails), the ``async with``
        exits the session in THIS task.
        """
        from langchain_mcp_adapters.sessions import StdioConnection, create_session
        from langchain_mcp_adapters.tools import load_mcp_tools

        ready = self._ready
        assert ready is not None  # get() creates the future before the task
        connection: StdioConnection = {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(SERVER_PATH)],
            "env": {**os.environ, **(self._env or {})},
        }
        try:
            async with AsyncExitStack() as stack:
                session = await stack.enter_async_context(create_session(connection))
                await session.initialize()
                ready.set_result(list(await load_mcp_tools(session)))
                await self._stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            if not ready.cancelled():
                ready.exception()  # retrieved: no "never retrieved" warning

    async def close(self) -> None:
        """Stop the owner task and wait for it (idempotent, safe from any task).

        The owner closes the session and the child inside its own task, so
        this works even when the session was opened from another task (M3
        Part A round 3). An owner still starting is cancelled (it would never
        reach the stop signal), and a still-pending future is failed so no
        ``get()`` waiter can hang (round 5).
        """
        task = self._task
        ready = self._ready
        if task is not None:
            self._stop.set()
            if ready is not None and not ready.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001 - cleanup must not raise
                _logger.error(
                    "mcp owner task failed",
                    extra={"event": "tool_error", "error": type(exc).__name__},
                )
        if ready is not None and not ready.done():
            ready.set_exception(RuntimeError("McpTools closed during startup"))
            ready.exception()  # retrieved: no "never retrieved" warning
        self._task = None
        self._ready = None
        self._stop = asyncio.Event()

    async def __aenter__(self) -> McpTools:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
