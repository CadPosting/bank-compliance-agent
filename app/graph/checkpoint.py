"""Checkpointer factories (M3 Part B, TDD 2).

One Postgres database holds both the vector table and the checkpointer
tables. The spec (M3 Part B) names the sync :class:`PostgresSaver` for the
CLI and the tests, but every graph node is async-only, so ``ainvoke`` — the
only path the CLI and the tests can take — needs the async
:class:`AsyncPostgresSaver` (see ``docs/ERRORS.md``). Both factories take
the psycopg connection string from :attr:`app.config.Settings.database_url_psycopg`
and run ``setup()`` on enter.

The sync factory stays because the spec names it: scripts and tools that
drive the graph synchronously (``graph.invoke``) use it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


@contextmanager
def postgres_saver(conn_string: str) -> Iterator[PostgresSaver]:
    """A sync ``PostgresSaver`` with its tables set up (CLI and tests)."""
    with PostgresSaver.from_conn_string(conn_string) as saver:
        saver.setup()
        yield saver


@asynccontextmanager
async def async_postgres_saver(
    conn_string: str, *, max_size: int = 5, timeout: float = 10.0
) -> AsyncIterator[AsyncPostgresSaver]:
    """The async saver on a small connection pool (TDD 2): setup runs on enter.

    A pool instead of one locked connection, so concurrent API threads do not
    queue behind each other, and a bounded ``connect_timeout``/pool timeout so
    an unreachable database fails start-up quickly instead of hanging.
    """
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(
        conn_string,
        min_size=1,
        max_size=max_size,
        timeout=timeout,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "connect_timeout": int(timeout),
        },
    ) as pool:
        await pool.wait(timeout=timeout)
        saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await saver.setup()
        yield saver
