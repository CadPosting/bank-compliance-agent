"""The exchange-rate MCP server over stdio (M3 Part A, TDD 6 ``tool_agent``).

One tool, ``get_exchange_rate(base, quote, date?)`` (TL-1), returning
``{rate, date, source}``. Sources are tried in order: the TCMB feed first
(``today.xml``, or the dated archive
``/kurlar/YYYYMM/DDMMYYYY.xml`` when a date is given), then Frankfurter
(``/v1/latest``, or ``/v1/YYYY-MM-DD`` when a date is given — Frankfurter
answers with the nearest earlier business day and reports that date). A
dated TCMB lookup can miss (weekend, holiday): a non-200 is a
:class:`RateError`, so the turn falls back. Security (SEC-8):

- HTTPS only, to two fixed hosts: ``www.tcmb.gov.tr`` and
  ``api.frankfurter.dev``;
- redirects are not followed and count as an error (a 3xx response fails
  that source);
- currency codes are checked against an allow-list;
- a ``date`` must be ISO ``YYYY-MM-DD``, a real date, not in the future
  and not before 1996-01-01.

The last good rate is cached for one hour; the cache key includes the date,
so one date never answers for another. When both sources fail the tool
returns a clear error result instead of raising a raw exception.

TCMB quotes every currency against TRY with a ``Unit`` (JPY is 100), so
every rate is ``selling(base) / selling(quote)`` and TRY is seeded as a
rate of 1 before the legs are checked (TCMB never lists TRY itself). The
rate used is ``ForexSelling`` (the bank's selling rate); the choice is
documented here and in docs/LOG.md. Malformed feed data (a zero or
negative ``Unit``, a non-finite or unparsable rate) becomes a
:class:`RateError`, so the source fails cleanly and falls back instead of
raising ``ZeroDivisionError``.

For offline tests the HTTP can be mocked two ways: unit tests pass an
``httpx.MockTransport`` to :func:`get_rate`, and the ``mcp``-marked
subprocess test sets ``RATES_MOCK_HTTP=1`` so the server answers from a
canned feed (M3 spec Part A).
"""

from __future__ import annotations

import datetime
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

#: SEC-8: the only two hosts the tool may call, both HTTPS. The dated
#: lookups stay on the same hosts: TCMB ``/kurlar/YYYYMM/DDMMYYYY.xml``
#: and Frankfurter ``/v1/YYYY-MM-DD`` (TL-1).
TCMB_URL = "https://www.tcmb.gov.tr/kurlar/today.xml"
FRANKFURTER_URL = "https://api.frankfurter.dev/v1/latest"

#: TL-1: the earliest date the tool accepts (the TCMB archive starts here).
EARLIEST_DATE = datetime.date(1996, 1, 1)

#: The strict ISO ``YYYY-MM-DD`` shape a ``date`` argument must have.
_DATE_SHAPE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: SEC-8: the currency codes the tool accepts.
ALLOWED_CURRENCIES = frozenset({"TRY", "USD", "EUR", "GBP", "CHF", "JPY", "SAR", "AED"})

#: The last good rate is cached for one hour (M3 spec Part A).
CACHE_TTL_SECONDS = 3600.0
HTTP_TIMEOUT_SECONDS = 10.0

#: The environment flag that makes the server answer from a canned feed.
MOCK_HTTP_ENV = "RATES_MOCK_HTTP"

#: The environment flag that shortens the cache TTL in mock mode only
#: (the ``mcp``-marked test exercises cache expiry without waiting an hour).
TTL_ENV = "RATES_MOCK_TTL_SECONDS"


class RateError(ValueError):
    """One source failed, or both did, or a code is not on the allow-list."""


# (base, quote, date-or-empty) -> (expiry, result). One process, one event
# loop: no lock. The date is part of the key (TL-1), so one date never
# answers for another.
_cache: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

# The canned feed's TCMB fetch count: each fetch raises the selling rate a
# step, so a test can tell a cache hit (same rate) from a refetch (new rate).
_mock_state: dict[str, int] = {"tcmb_fetches": 0}


def _client(transport: httpx.BaseTransport | None) -> httpx.AsyncClient:
    """The one client shape every source uses: HTTPS, no redirects (SEC-8)."""
    return httpx.AsyncClient(
        follow_redirects=False, timeout=HTTP_TIMEOUT_SECONDS, transport=transport
    )


def _mock_tcmb_xml(selling: float) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Tarih_Date Tarih="23.12.2026" Date="12/23/2026" Bulten_No="2026/242">'
        '<Currency CrossOrder="0" CurrencyCode="USD"><Unit>1</Unit>'
        "<ForexBuying>42.1000</ForexBuying>"
        f"<ForexSelling>{selling:.4f}</ForexSelling></Currency>"
        '<Currency CrossOrder="1" CurrencyCode="EUR"><Unit>1</Unit>'
        "<ForexBuying>45.0000</ForexBuying>"
        "<ForexSelling>45.1000</ForexSelling></Currency>"
        "</Tarih_Date>"
    )


def _mock_transport() -> httpx.MockTransport:
    """A canned feed for ``RATES_MOCK_HTTP=1``: TCMB answers, Frankfurter too.

    Stateful: every TCMB fetch counts, and the canned USD selling rate steps
    up with the count, so repeated calls prove the server's cache (one fetch
    per cache window) without any external counter.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "www.tcmb.gov.tr":
            _mock_state["tcmb_fetches"] += 1
            selling = 42.2 + 0.5 * (_mock_state["tcmb_fetches"] - 1)
            return httpx.Response(200, text=_mock_tcmb_xml(selling))
        base = request.url.params.get("base", "USD")
        symbols = request.url.params.get("symbols", "TRY")
        return httpx.Response(
            200,
            json={"amount": 1.0, "base": base, "date": "2026-12-23", "rates": {symbols: 42.2}},
        )

    return httpx.MockTransport(handler)


def _positive(text: str | None, what: str) -> float:
    """A feed value that must be a finite positive number, else RateError.

    A zero or negative ``Unit``, a non-finite rate or an unparsable value is
    malformed data (M3 Part A review): it becomes a :class:`RateError`, so
    the source fails cleanly and the caller falls back instead of raising
    ``ZeroDivisionError`` or returning a nonsense rate.
    """
    if text is None or not text.strip():
        raise RateError(f"TCMB feed is missing {what}")
    try:
        value = float(text)
    except ValueError:
        raise RateError(f"TCMB {what} is not a number: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise RateError(f"TCMB {what} must be a finite positive number, got {text!r}")
    return value


def _validate(base: str, quote: str) -> tuple[str, str]:
    base, quote = base.strip().upper(), quote.strip().upper()
    for code in (base, quote):
        if code not in ALLOWED_CURRENCIES:
            raise RateError(f"unknown currency code: {code!r}")
    return base, quote


def _validate_date(value: str) -> datetime.date:
    """Parse the ``date`` argument; anything else is a :class:`RateError`.

    The shape must be ISO ``YYYY-MM-DD``; the value must be a real calendar
    date, not in the future and not before the earliest supported date
    (TL-1). ``date.fromisoformat`` alone would accept ``2026-1-3`` and would
    not reject the future, so both checks are explicit.
    """
    if not _DATE_SHAPE.match(value):
        raise RateError(f"date must be ISO YYYY-MM-DD, got {value!r}")
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError as exc:
        raise RateError(f"date is not a real calendar date: {value!r}") from exc
    if parsed > datetime.date.today():
        raise RateError(f"date is in the future: {value!r}")
    if parsed < EARLIEST_DATE:
        raise RateError(
            f"date is before the earliest supported date {EARLIEST_DATE.isoformat()}: {value!r}"
        )
    return parsed


def _tcmb_archive_url(day: datetime.date) -> str:
    """The dated TCMB archive file URL for ``day`` (TL-1)."""
    return f"https://www.tcmb.gov.tr/kurlar/{day:%Y%m}/{day:%d%m%Y}.xml"


def _frankfurter_dated_url(day: datetime.date, base: str, quote: str) -> str:
    """The dated Frankfurter URL for ``day`` (TL-1). The API answers with the
    nearest earlier business day and reports that date in ``date``."""
    return f"https://api.frankfurter.dev/v1/{day.isoformat()}?base={base}&symbols={quote}"


def _cache_ttl() -> float:
    """The cache TTL: one hour, or the ``RATES_MOCK_TTL_SECONDS`` override.

    The override applies in mock mode only, so a stray environment variable
    cannot change production behaviour (the ``mcp`` test uses it to exercise
    expiry quickly).
    """
    if os.environ.get(MOCK_HTTP_ENV) == "1":
        raw = os.environ.get(TTL_ENV)
        if raw is not None and raw.strip():
            try:
                ttl = float(raw)
            except ValueError:
                raise RateError(f"{TTL_ENV} is not a number: {raw!r}") from None
            if math.isfinite(ttl) and ttl >= 0:
                return ttl
    return CACHE_TTL_SECONDS


async def _fetch_tcmb(
    client: httpx.AsyncClient, base: str, quote: str, day: datetime.date | None = None
) -> dict[str, Any]:
    """Parse TCMB ``today.xml`` or the dated archive file; RateError on failure.

    A non-200 response (including a 3xx the client never follows) is a
    failure, so a redirect counts as an error (SEC-8). A dated lookup of a
    weekend or holiday is a 404: also a :class:`RateError`, so the caller
    falls back to Frankfurter (TL-1).

    TCMB does not list TRY itself: it quotes every currency against TRY.
    TRY is therefore seeded as a rate of 1 before the legs are checked, so
    ``TRY/USD``, ``USD/TRY`` and ``TRY/TRY`` are served from TCMB instead
    of falling back (M3 Part A review).
    """
    url = TCMB_URL if day is None else _tcmb_archive_url(day)
    response = await client.get(url)
    if response.status_code != 200:
        raise RateError(f"TCMB returned HTTP {response.status_code} for {url}")
    root = ET.fromstring(response.text)
    date = root.attrib.get("Tarih") or root.attrib.get("Date") or ""
    # TCMB quotes against TRY: code -> selling rate per unit; TRY is 1.
    rates: dict[str, float] = {"TRY": 1.0}
    for currency in root.iter("Currency"):
        code = currency.attrib.get("CurrencyCode")
        if not code:
            continue
        try:
            selling = _positive(currency.findtext("ForexSelling"), f"ForexSelling for {code}")
            unit_text = currency.findtext("Unit")
            unit = _positive(unit_text, f"Unit for {code}") if unit_text else 1.0
        except RateError:
            # One bad row must not sink the feed: the live feed lists XDR with
            # an empty ForexSelling. Skip it; a missing base/quote fails below.
            continue
        rates[code] = selling / unit
    if base not in rates:
        raise RateError(f"TCMB has no rate for {base}")
    if quote not in rates:
        raise RateError(f"TCMB has no rate for {quote}")
    rate = rates[base] / rates[quote]
    return {"rate": rate, "date": date, "source": "tcmb"}


async def _fetch_frankfurter(
    client: httpx.AsyncClient, base: str, quote: str, day: datetime.date | None = None
) -> dict[str, Any]:
    """One Frankfurter call (``latest`` or the dated ``/v1/YYYY-MM-DD``).

    The dated call answers with the nearest earlier business day; the date
    reported back is the one the API states, never the requested one
    (TL-1). Raises :class:`RateError` on failure.
    """
    if day is None:
        response = await client.get(FRANKFURTER_URL, params={"base": base, "symbols": quote})
    else:
        response = await client.get(_frankfurter_dated_url(day, base, quote))
    if response.status_code != 200:
        raise RateError(f"Frankfurter returned HTTP {response.status_code}")
    data = response.json()
    rates = data.get("rates")
    if not isinstance(rates, dict):
        raise RateError("Frankfurter response has no rates object")
    rate = rates.get(quote)
    if rate is None:
        raise RateError(f"Frankfurter has no rate for {quote}")
    try:
        value = float(rate)
    except (TypeError, ValueError):
        raise RateError(f"Frankfurter rate is not a number: {rate!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise RateError(f"Frankfurter rate must be a finite positive number, got {rate!r}")
    return {"rate": value, "date": str(data.get("date", "")), "source": "frankfurter"}


async def get_rate(
    base: str,
    quote: str,
    date: str | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """The rate for one pair: cache first, then TCMB, then Frankfurter.

    ``date`` is an optional ISO ``YYYY-MM-DD`` (TL-1): the TCMB dated
    archive is tried first and Frankfurter's dated endpoint second, which
    answers with the nearest earlier business day and reports that date.
    The cache key includes the date, so one date never answers for another.

    ``transport`` injects an ``httpx.MockTransport`` (unit tests); ``now``
    injects the clock for the one-hour cache (unit tests). With no
    ``transport`` and ``RATES_MOCK_HTTP=1`` in the environment, the canned
    feed is used (the ``mcp`` subprocess test). Raises :class:`RateError`
    when both sources fail.
    """
    base, quote = _validate(base, quote)
    day = _validate_date(date) if date is not None else None
    key = (base, quote, day.isoformat() if day is not None else "")
    clock = time.monotonic() if now is None else now
    cached = _cache.get(key)
    if cached is not None and cached[0] > clock:
        return dict(cached[1])
    if transport is None and os.environ.get(MOCK_HTTP_ENV) == "1":
        transport = _mock_transport()
    ttl = _cache_ttl()
    async with _client(transport) as client:
        for fetch in (_fetch_tcmb, _fetch_frankfurter):
            try:
                result = await fetch(client, base, quote, day)
            except (RateError, httpx.HTTPError, ET.ParseError, ValueError, KeyError):
                continue  # this source is down; try the next one
            _cache[key] = (clock + ttl, result)
            return dict(result)
    raise RateError("no exchange-rate source is available right now")


mcp = FastMCP("rates")


@mcp.tool()
async def get_exchange_rate(base: str, quote: str, date: str | None = None) -> dict[str, Any]:
    """The exchange rate for one currency pair, optionally for a past date.

    Pass ``date`` as ISO ``YYYY-MM-DD`` whenever the user names a date
    ("USD on 2024-05-01", "last Friday's rate" -> that Friday's date); omit
    it for the latest rate. The result's ``date`` is the date the rate
    actually comes from: TCMB answers with the requested date when it has
    that day, and Frankfurter answers with the nearest earlier business day
    and states that date.

    Returns {"rate": float, "date": str, "source": str} on success and
    {"error": str} when the rate is unavailable or a code/date is invalid;
    it never raises a raw exception (M3 spec Part A).
    """
    try:
        return await get_rate(base, quote, date)
    except Exception as exc:  # the tool reports an error result, never raises
        return {"error": f"exchange rate unavailable: {exc}"}


if __name__ == "__main__":
    mcp.run(transport="stdio")
