"""``PgDailyCounter`` against the local Docker Postgres. Skipped by default;
run with ``pytest --run-db`` (or ``-m db``). No other test needs Docker.

Only ``test-``-prefixed model rows are touched: the deletes carry a
``WHERE model LIKE 'test-%'`` so a shared database keeps its real rows.
"""

from __future__ import annotations

import os

import pytest
from psycopg_pool import AsyncConnectionPool

from app.llm import PgDailyCounter, _quota_day

_DDL = """
CREATE TABLE IF NOT EXISTS quota_daily (
    model text NOT NULL,
    day date NOT NULL,
    requests int NOT NULL,
    PRIMARY KEY (model, day)
)
"""

_DELETE_TEST_ROWS = "DELETE FROM quota_daily WHERE model LIKE 'test-%'"


@pytest.mark.db
async def test_pg_daily_counter_increments_one_row_per_model_per_day() -> None:
    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    async with AsyncConnectionPool(url, min_size=1, max_size=2, open=False) as pool:
        await pool.wait(timeout=5)
        async with pool.connection() as conn:
            await conn.execute(_DDL)
            await conn.execute(_DELETE_TEST_ROWS)
            await conn.commit()

        counter = PgDailyCounter(pool)
        today = _quota_day()
        assert await counter.increment("test-model-a") == 1
        assert await counter.increment("test-model-a") == 2
        assert await counter.increment("test-model-b") == 1

        async with pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT model, day, requests FROM quota_daily "
                "WHERE model LIKE 'test-%' ORDER BY model"
            )
            rows = await cursor.fetchall()
        assert rows == [("test-model-a", today, 2), ("test-model-b", today, 1)]

        async with pool.connection() as conn:
            await conn.execute(_DELETE_TEST_ROWS)
            await conn.commit()


@pytest.mark.db
async def test_pg_daily_counter_creates_its_table_on_an_existing_database() -> None:
    # Codex M2-A round 5: an existing volume never re-runs db/init.sql. Use a
    # throwaway schema so the real quota_daily table is never touched.
    import uuid

    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
        await admin.wait(timeout=5)
        async with admin.connection() as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
            await conn.commit()
    try:
        async with AsyncConnectionPool(
            url,
            min_size=1,
            max_size=1,
            open=False,
            kwargs={"options": f"-c search_path={schema}", "autocommit": True},
        ) as pool:
            await pool.wait(timeout=5)
            counter = PgDailyCounter(pool)
            assert await counter.increment("test-model-a") == 1
            assert await counter.increment("test-model-a") == 2
    finally:
        async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
            await admin.wait(timeout=5)
            async with admin.connection() as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
                await conn.commit()


@pytest.mark.db
async def test_pg_try_reserve_refuses_over_cap_then_fits() -> None:
    # Codex finding: 950 used, a 100 reservation is refused and the count
    # stays 950; a 50 reservation then succeeds (1000).
    import uuid

    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
        await admin.wait(timeout=5)
        async with admin.connection() as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
            await conn.commit()
    try:
        async with AsyncConnectionPool(
            url,
            min_size=1,
            max_size=1,
            open=False,
            kwargs={"options": f"-c search_path={schema}"},
        ) as pool:
            await pool.wait(timeout=5)
            counter = PgDailyCounter(pool)
            async with pool.connection() as conn:
                await conn.execute(_DDL)  # seed before the counter's first use
                await conn.execute(
                    "INSERT INTO quota_daily (model, day, requests) VALUES (%s, %s, %s)",
                    ("test-model-a", _quota_day(), 950),
                )
                await conn.commit()
            assert await counter.try_reserve("test-model-a", 100, 1000) is None
            async with pool.connection() as conn:
                cursor = await conn.execute(
                    "SELECT requests FROM quota_daily WHERE model = 'test-model-a'"
                )
                row = await cursor.fetchone()
            assert row == (950,), "the refused reservation moved the counter"
            assert await counter.try_reserve("test-model-a", 50, 1000) == 1000
    finally:
        async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
            await admin.wait(timeout=5)
            async with admin.connection() as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
                await conn.commit()


@pytest.mark.db
async def test_pg_try_reserve_concurrent_reservations_respect_the_cap() -> None:
    # 10 concurrent try_reserve(n=150, cap=1000): exactly 6 fit (900 used),
    # the other 4 are refused and the count ends at 900.
    import asyncio
    import uuid

    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
        await admin.wait(timeout=5)
        async with admin.connection() as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
            await conn.commit()
    try:
        async with AsyncConnectionPool(
            url,
            min_size=4,
            max_size=4,
            open=False,
            kwargs={"options": f"-c search_path={schema}"},
        ) as pool:
            await pool.wait(timeout=5)
            counter = PgDailyCounter(pool)
            results = await asyncio.gather(
                *(counter.try_reserve("test-model-a", 150, 1000) for _ in range(10))
            )
            accepted = sorted(r for r in results if r is not None)
            assert accepted == [150, 300, 450, 600, 750, 900]
            async with pool.connection() as conn:
                cursor = await conn.execute(
                    "SELECT requests FROM quota_daily WHERE model = 'test-model-a'"
                )
                row = await cursor.fetchone()
            assert row == (900,)
    finally:
        async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
            await admin.wait(timeout=5)
            async with admin.connection() as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
                await conn.commit()


@pytest.mark.db
async def test_pg_daily_counter_concurrent_first_use_without_autocommit() -> None:
    # Codex M2-A round 6: concurrent first calls on a non-autocommit pool must
    # all see the committed table.
    import asyncio
    import uuid

    url = os.environ.get("DATABASE_URL", "postgresql://app:app@127.0.0.1:5432/agent")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
        await admin.wait(timeout=5)
        async with admin.connection() as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
            await conn.commit()
    try:
        async with AsyncConnectionPool(
            url,
            min_size=4,
            max_size=4,
            open=False,
            kwargs={"options": f"-c search_path={schema}"},
        ) as pool:
            await pool.wait(timeout=5)
            counter = PgDailyCounter(pool)
            results = await asyncio.gather(*(counter.increment("test-model-a") for _ in range(8)))
            assert sorted(results) == list(range(1, 9))
    finally:
        async with AsyncConnectionPool(url, min_size=1, max_size=1, open=False) as admin:
            await admin.wait(timeout=5)
            async with admin.connection() as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
                await conn.commit()
