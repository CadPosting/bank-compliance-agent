"""Rate limiting, daily budget defaults, and per-thread locks (SEC-5, SEC-13).

Single-process deployment assumption (TDD 2.1, owner decision 2026-12-22):
one Uvicorn worker sees every request, so rolling-window limiters and
per-thread locks are exact within the process. Daily budgets use
:class:`app.llm.PgDailyCounter` so counts persist across restarts in
Postgres (Pacific quota day, atomic upsert); tests inject
:class:`app.llm.MemoryDailyCounter`.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

#: Default SEC-13 global cap across all clients for model-triggering turns.
DEFAULT_GLOBAL_RATE_LIMIT = "40/minute"
#: Default SEC-13 daily budget across all clients for messages + resumes.
DEFAULT_DAILY_TURN_BUDGET = 250
#: Default SEC-13 per-IP cap for thread creation.
DEFAULT_THREAD_RATE_LIMIT = "10/minute"
#: Default SEC-13 daily cap across all clients for thread creation.
DEFAULT_DAILY_THREAD_BUDGET = 100

#: Daily budget bucket keys (Pacific quota day) in ``quota_daily``.
DAILY_BUCKET_TURNS = "api-turns"
DAILY_BUCKET_THREADS = "api-threads"

#: HTTP 503 message required by SEC-13 when global caps or daily budgets are hit.
QUOTA_EXHAUSTED_MESSAGE = "demo quota used up for today"

_RATE_PATTERN = re.compile(r"^\s*(\d+)\s*/\s*(\d*)\s*(second|minute|hour|day)s?\s*$", re.I)
_UNIT_SECONDS = {
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
}

# Bound in-memory key tracking so spoofed IPs or thread ids cannot grow memory.
_MAX_TRACKED_KEYS = 4096


def parse_rate_limit(spec: str) -> tuple[int, float]:
    """Parse a limit string like ``"20/minute"`` or ``"5/10seconds"``.

    Returns ``(max_requests, window_seconds)``. Raises ``ValueError`` for
    malformed or non-positive limits.
    """
    match = _RATE_PATTERN.match(spec)
    if not match:
        raise ValueError(f"Invalid rate limit specification: {spec!r}")
    count = int(match.group(1))
    multiplier = int(match.group(2)) if match.group(2) else 1
    unit = match.group(3).lower()
    if count <= 0 or multiplier <= 0:
        raise ValueError(f"Rate limit values must be positive: {spec!r}")
    return count, multiplier * _UNIT_SECONDS[unit]


class RollingWindowLimiter:
    """Rolling-window limiter that rejects immediately with ``Retry-After``."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    @classmethod
    def from_spec(cls, spec: str) -> RollingWindowLimiter:
        """Build a limiter from a string such as ``"20/minute"``."""
        count, window = parse_rate_limit(spec)
        return cls(count, window)

    def _prune_key(self, key: str, now: float) -> deque[float] | None:
        bucket = self._buckets.get(key)
        if bucket is None:
            return None
        cutoff = now - self._window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            del self._buckets[key]
            return None
        return bucket

    def _prune_stale_keys(self, now: float) -> None:
        cutoff = now - self._window_seconds
        stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for key in stale:
            del self._buckets[key]

    async def check(self, key: str) -> tuple[bool, int]:
        """Record one request for ``key`` if allowed.

        Returns ``(True, 0)`` when allowed, or ``(False, retry_after_seconds)``
        when the window is full.
        """
        async with self._lock:
            now = time.monotonic()
            if len(self._buckets) >= _MAX_TRACKED_KEYS:
                self._prune_stale_keys(now)
            bucket = self._prune_key(key, now)
            if bucket is None:
                if len(self._buckets) >= _MAX_TRACKED_KEYS:
                    # Fail closed if active unique keys saturate the bounded table.
                    return False, max(1, math.ceil(self._window_seconds))
                bucket = deque()
                self._buckets[key] = bucket
            if len(bucket) >= self._max_requests:
                wait = (bucket[0] + self._window_seconds) - now
                return False, max(1, math.ceil(wait))
            bucket.append(now)
            return True, 0


class ThreadLockCapacityError(RuntimeError):
    """Raised when too many distinct threads are active simultaneously."""


class _ThreadLockEntry:
    __slots__ = ("lock", "users")

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.users = 0


class ThreadLockRegistry:
    """Bounded per-thread ``asyncio.Lock`` registry with automatic cleanup.

    Serializes concurrent graph operations (messages and resumes) targeting
    the same ``thread_id``. Entries are reference-counted and removed as soon
    as the last holder/waiter exits.
    """

    def __init__(self, max_entries: int = _MAX_TRACKED_KEYS) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: dict[str, _ThreadLockEntry] = {}

    @property
    def active_count(self) -> int:
        """Number of thread ids currently holding or waiting on a lock."""
        return len(self._entries)

    @asynccontextmanager
    async def acquire(self, thread_id: str) -> AsyncIterator[None]:
        entry = self._entries.get(thread_id)
        if entry is None:
            if len(self._entries) >= self._max_entries:
                raise ThreadLockCapacityError("too many active threads")
            entry = _ThreadLockEntry()
            self._entries[thread_id] = entry
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if entry.users == 0 and self._entries.get(thread_id) is entry:
                del self._entries[thread_id]
