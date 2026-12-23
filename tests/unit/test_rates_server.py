"""Unit tests for the rates MCP server (M3 Part A): HTTP mocked with
``httpx.MockTransport``, the clock injected for the one-hour cache. No real
HTTP, no real model, no subprocess.

The six cases the M3 spec Part A lists: TCMB works, TCMB down falls back to
Frankfurter, both sources down, a bad currency, a redirect is treated as an
error, and the cache is hit within the hour. The dated cases (TL-1): the
dated TCMB archive, a dated 404 falling back to dated Frankfurter, bad and
future dates rejected, and a per-date cache.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from mcp_servers.rates import server


@pytest.fixture(autouse=True)
def clear_cache() -> Any:
    """The rate cache and mock state are module-global; every test starts empty."""
    server._cache.clear()
    server._mock_state["tcmb_fetches"] = 0
    yield
    server._cache.clear()
    server._mock_state["tcmb_fetches"] = 0


def _tcmb_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Tarih_Date Tarih="23.12.2026" Date="12/23/2026" Bulten_No="2026/242">'
        '<Currency CurrencyCode="USD"><Unit>1</Unit>'
        "<ForexSelling>42.2000</ForexSelling></Currency>"
        '<Currency CurrencyCode="EUR"><Unit>1</Unit>'
        "<ForexSelling>45.1000</ForexSelling></Currency>"
        "</Tarih_Date>"
    )


def _frankfurter_json(base: str = "USD", quote: str = "TRY", rate: float = 42.5) -> dict:
    return {"amount": 1.0, "base": base, "date": "2026-12-23", "rates": {quote: rate}}


def _handler(
    tcmb: Any = None, frankfurter: Any = None
) -> Any:  # (httpx.Request) -> httpx.Response | exception
    def handle(request: httpx.Request) -> httpx.Response:
        response = tcmb if request.url.host == "www.tcmb.gov.tr" else frankfurter
        if response is None:
            response = httpx.Response(200, text=_tcmb_xml())
        if isinstance(response, Exception):
            raise response
        return response

    return handle


async def test_tcmb_works() -> None:
    transport = httpx.MockTransport(_handler(tcmb=httpx.Response(200, text=_tcmb_xml())))
    result = await server.get_rate("USD", "TRY", transport=transport)
    assert result == {"rate": 42.2, "date": "23.12.2026", "source": "tcmb"}


async def test_tcmb_down_falls_back_to_frankfurter() -> None:
    transport = httpx.MockTransport(
        _handler(
            tcmb=httpx.ConnectError("tcmb down"),
            frankfurter=httpx.Response(200, json=_frankfurter_json()),
        )
    )
    result = await server.get_rate("USD", "TRY", transport=transport)
    assert result == {"rate": 42.5, "date": "2026-12-23", "source": "frankfurter"}


async def test_both_sources_down_raises_a_clear_error() -> None:
    transport = httpx.MockTransport(
        _handler(tcmb=httpx.ConnectError("down"), frankfurter=httpx.ReadTimeout("down"))
    )
    with pytest.raises(server.RateError) as excinfo:
        await server.get_rate("USD", "TRY", transport=transport)
    assert "no exchange-rate source" in str(excinfo.value)


async def test_tool_reports_an_error_instead_of_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    # TL-3: the tool never raises a raw exception; it returns an error result.
    async def boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("feed exploded")

    monkeypatch.setattr(server, "get_rate", boom)
    result = await server.get_exchange_rate("USD", "TRY")
    assert "error" in result
    assert "feed exploded" in result["error"]


async def test_a_bad_currency_is_rejected() -> None:
    transport = httpx.MockTransport(_handler())
    with pytest.raises(server.RateError):
        await server.get_rate("USD", "XYZ", transport=transport)


async def test_a_redirect_counts_as_an_error_and_falls_back() -> None:
    # SEC-8: the client never follows the redirect; the 3xx fails TCMB and
    # the turn falls back to Frankfurter.
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "www.tcmb.gov.tr":
            return httpx.Response(301, headers={"location": "https://evil.example.com/x"})
        return httpx.Response(200, json=_frankfurter_json())

    transport = httpx.MockTransport(handle)
    result = await server.get_rate("USD", "TRY", transport=transport)
    assert result["source"] == "frankfurter"
    # The redirect target was never requested: one call per source, no more.
    assert calls == ["www.tcmb.gov.tr", "api.frankfurter.dev"]


async def test_the_cache_is_hit_within_the_hour() -> None:
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(200, text=_tcmb_xml())

    transport = httpx.MockTransport(handle)
    first = await server.get_rate("USD", "TRY", transport=transport, now=1000.0)
    assert len(calls) == 1
    # One second before the hour is up: the cache answers, no HTTP.
    second = await server.get_rate("USD", "TRY", transport=transport, now=4599.0)
    assert second == first
    assert len(calls) == 1
    # One second past the hour: the cache expired, HTTP runs again.
    third = await server.get_rate("USD", "TRY", transport=transport, now=4601.0)
    assert third == first
    assert len(calls) == 2


async def test_try_pairs_are_served_from_tcmb() -> None:
    # M3 Part A review: TRY is the quote currency of every TCMB rate, so a
    # TRY leg used to fail the base check. TRY is seeded as a rate of 1.
    transport = httpx.MockTransport(_handler(tcmb=httpx.Response(200, text=_tcmb_xml())))
    usd_try = await server.get_rate("USD", "TRY", transport=transport)
    assert usd_try == {"rate": 42.2, "date": "23.12.2026", "source": "tcmb"}
    try_usd = await server.get_rate("TRY", "USD", transport=transport)
    assert try_usd["rate"] == pytest.approx(1 / 42.2)
    assert try_usd["source"] == "tcmb"
    try_try = await server.get_rate("TRY", "TRY", transport=transport)
    assert try_try["rate"] == pytest.approx(1.0)
    assert try_try["source"] == "tcmb"


async def test_malformed_tcmb_feed_falls_back_instead_of_crashing() -> None:
    # M3 Part A review: a zero Unit raised ZeroDivisionError, which escaped
    # the per-source error handling. A malformed feed is now a RateError, so
    # the turn falls back to Frankfurter instead of crashing the tool.
    zero_unit = (
        '<Tarih_Date Tarih="23.12.2026"><Currency CurrencyCode="USD"><Unit>0</Unit>'
        "<ForexSelling>42.2</ForexSelling></Currency></Tarih_Date>"
    )
    transport = httpx.MockTransport(
        _handler(
            tcmb=httpx.Response(200, text=zero_unit),
            frankfurter=httpx.Response(200, json=_frankfurter_json()),
        )
    )
    result = await server.get_rate("USD", "TRY", transport=transport)
    assert result == {"rate": 42.5, "date": "2026-12-23", "source": "frankfurter"}


async def test_unparsable_tcmb_rate_falls_back() -> None:
    garbage = (
        '<Tarih_Date Tarih="23.12.2026"><Currency CurrencyCode="USD"><Unit>1</Unit>'
        "<ForexSelling>otuz iki</ForexSelling></Currency></Tarih_Date>"
    )
    transport = httpx.MockTransport(
        _handler(
            tcmb=httpx.Response(200, text=garbage),
            frankfurter=httpx.Response(200, json=_frankfurter_json()),
        )
    )
    result = await server.get_rate("USD", "TRY", transport=transport)
    assert result["source"] == "frankfurter"


async def test_cross_rates_use_the_tcmb_unit() -> None:
    # JPY is quoted per 100 yen; USD/EUR must come out as a cross rate.
    xml = (
        '<Tarih_Date Tarih="23.12.2026"><Currency CurrencyCode="USD"><Unit>1</Unit>'
        "<ForexSelling>42.2</ForexSelling></Currency>"
        '<Currency CurrencyCode="EUR"><Unit>1</Unit>'
        "<ForexSelling>45.1</ForexSelling></Currency>"
        '<Currency CurrencyCode="JPY"><Unit>100</Unit>'
        "<ForexSelling>27.0</ForexSelling></Currency></Tarih_Date>"
    )
    transport = httpx.MockTransport(_handler(tcmb=httpx.Response(200, text=xml)))
    eur_usd = await server.get_rate("EUR", "USD", transport=transport)
    assert eur_usd["rate"] == pytest.approx(45.1 / 42.2)
    usd_jpy = await server.get_rate("USD", "JPY", transport=transport)
    assert usd_jpy["rate"] == pytest.approx(42.2 / 0.27)


async def test_one_empty_row_does_not_sink_the_tcmb_feed() -> None:
    # Live feed (2026-12-23) lists XDR with an empty ForexSelling. That row is
    # skipped; USD/TRY must still come from TCMB, not the fallback.
    xml = (
        '<Tarih_Date Tarih="23.12.2026">'
        '<Currency CurrencyCode="USD"><Unit>1</Unit><ForexSelling>51.4670</ForexSelling></Currency>'
        '<Currency CurrencyCode="XDR"><Unit>1</Unit><ForexSelling></ForexSelling></Currency>'
        "</Tarih_Date>"
    )
    transport = httpx.MockTransport(_handler(tcmb=httpx.Response(200, text=xml)))
    result = await server.get_rate("USD", "TRY", transport=transport)
    assert result == {"rate": 51.467, "date": "23.12.2026", "source": "tcmb"}


# --- TL-1: dated lookups ---------------------------------------------------


def _dated_tcmb_xml(date_tr: str = "16.06.2025") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Tarih_Date Tarih="{date_tr}" Bulten_No="2025/117">'
        '<Currency CurrencyCode="USD"><Unit>1</Unit>'
        "<ForexSelling>37.5000</ForexSelling></Currency>"
        "</Tarih_Date>"
    )


def _dated_frankfurter_json(date: str = "2025-06-13", rate: float = 37.6) -> dict:
    return {"amount": 1.0, "base": "USD", "date": date, "rates": {"TRY": rate}}


async def test_dated_tcmb_lookup_uses_the_archive_url() -> None:
    # TL-1: a date goes to the TCMB archive file, not today.xml, and the
    # result reports the date the feed states.
    urls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, text=_dated_tcmb_xml())

    transport = httpx.MockTransport(handle)
    result = await server.get_rate("USD", "TRY", "2025-06-16", transport=transport)
    assert result == {"rate": 37.5, "date": "16.06.2025", "source": "tcmb"}
    assert urls == ["https://www.tcmb.gov.tr/kurlar/202506/16062025.xml"]


async def test_dated_tcmb_404_falls_back_to_dated_frankfurter() -> None:
    # TL-1: a weekend/holiday has no archive file (404); the dated Frankfurter
    # endpoint answers with the nearest earlier business day and reports that
    # date, not the requested one.
    urls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.host == "www.tcmb.gov.tr":
            return httpx.Response(404)
        return httpx.Response(200, json=_dated_frankfurter_json(date="2025-06-13"))

    transport = httpx.MockTransport(handle)
    result = await server.get_rate("USD", "TRY", "2025-06-15", transport=transport)
    assert result == {"rate": 37.6, "date": "2025-06-13", "source": "frankfurter"}
    assert urls == [
        "https://www.tcmb.gov.tr/kurlar/202506/15062025.xml",
        "https://api.frankfurter.dev/v1/2025-06-15?base=USD&symbols=TRY",
    ]


@pytest.mark.parametrize("bad", ["23-12-2026", "2026-1-3", "2026-13-45", "not-a-date", ""])
async def test_a_bad_date_is_rejected_without_any_http(bad: str) -> None:
    # TL-1: the shape must be ISO YYYY-MM-DD and a real calendar date; the
    # rejection happens before any request leaves the process.
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(200, text=_tcmb_xml())

    transport = httpx.MockTransport(handle)
    with pytest.raises(server.RateError):
        await server.get_rate("USD", "TRY", bad, transport=transport)
    assert calls == []


async def test_a_future_date_is_rejected() -> None:
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(200, text=_tcmb_xml())

    transport = httpx.MockTransport(handle)
    with pytest.raises(server.RateError, match="future"):
        await server.get_rate("USD", "TRY", "2099-01-01", transport=transport)
    assert calls == []


async def test_a_date_before_the_archive_is_rejected() -> None:
    with pytest.raises(server.RateError):
        await server.get_rate("USD", "TRY", "1995-12-31", transport=httpx.MockTransport(_handler()))


async def test_the_cache_is_per_date() -> None:
    # TL-1: the cache key includes the date. The same date hits the cache;
    # a different date for the same pair is a separate entry.
    urls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, text=_dated_tcmb_xml())

    transport = httpx.MockTransport(handle)
    first = await server.get_rate("USD", "TRY", "2025-06-16", transport=transport, now=1000.0)
    assert len(urls) == 1
    # Same date, inside the hour: the cache answers, no HTTP.
    again = await server.get_rate("USD", "TRY", "2025-06-16", transport=transport, now=1001.0)
    assert again == first
    assert len(urls) == 1
    # Different date: a separate cache entry, so HTTP runs again.
    await server.get_rate("USD", "TRY", "2025-06-17", transport=transport, now=1002.0)
    assert len(urls) == 2
    assert urls[1] == "https://www.tcmb.gov.tr/kurlar/202506/17062025.xml"
    # And the undated lookup is its own entry too.
    await server.get_rate("USD", "TRY", transport=transport, now=1003.0)
    assert len(urls) == 3
    assert urls[2] == server.TCMB_URL
