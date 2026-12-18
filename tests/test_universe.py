"""Tests for axion.universe. The Wikipedia page is faked: no internet needed."""

import datetime as dt
from types import SimpleNamespace

import pytest

from axion import store, universe

UTC = dt.UTC
PAGE = """
<html><body>
<table class="wikitable"><tr><th>Not this table</th></tr><tr><td>X</td></tr></table>
<table class="wikitable sortable" id="constituents">
<tbody>
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>
<tr><td><a href="/x">MMM</a></td><td><a>3M</a></td><td>Industrials</td><td>Conglomerates</td></tr>
<tr><td>BRK.B</td><td>Berkshire
  Hathaway</td><td>Financials</td><td>Insurance</td></tr>
<tr><td>AAPL</td><td>Apple Inc.<sup>[1]</sup></td><td>Information Technology</td>
<td><table><tr><td>a nested table is ignored</td></tr></table></td></tr>
</tbody></table>
<table id="changes"><tr><th>Date</th></tr><tr><td>2020</td></tr></table>
</body></html>
"""


def test_parses_ticker_name_and_sector_from_the_constituents_table():
    members = universe.parse_constituents(PAGE)

    assert members == [
        {"ticker": "MMM", "name": "3M", "sector": "Industrials"},
        {"ticker": "BRK.B", "name": "Berkshire Hathaway", "sector": "Financials"},
        {"ticker": "AAPL", "name": "Apple Inc.[1]", "sector": "Information Technology"},
    ]


def test_a_page_without_the_table_is_an_error():
    with pytest.raises(ValueError):
        universe.parse_constituents("<html><table><tr><td>x</td></tr></table></html>")


def test_changed_columns_are_an_error():
    page = PAGE.replace("<th>Security</th>", "<th>Company</th>")
    with pytest.raises(ValueError, match="columns have changed"):
        universe.parse_constituents(page)


def test_a_repeated_ticker_is_an_error():
    page = PAGE.replace("<td>AAPL</td>", "<td>MMM</td>")
    with pytest.raises(ValueError, match="twice"):
        universe.parse_constituents(page)


def test_fetch_adds_spy_and_sends_no_personal_details(monkeypatch):
    calls = []

    def fake_get(url, headers, **options):
        calls.append((url, headers))
        return SimpleNamespace(text=PAGE, raise_for_status=lambda: None)

    monkeypatch.setattr(universe.httpx, "get", fake_get)
    members = universe.fetch_universe()

    assert members[-1]["ticker"] == "SPY"
    assert [url for url, _ in calls] == [universe.SOURCE_URL]
    assert "@" not in calls[0][1]["User-Agent"]


def test_stock_tickers_leaves_out_the_benchmark(tmp_path):
    con = store.connect(tmp_path / "test.duckdb")
    now = dt.datetime(2026, 12, 18, tzinfo=UTC)
    rows = universe.parse_constituents(PAGE) + [
        {"ticker": "SPY", "name": "SPDR", "sector": "ETF"}
    ]
    store.insert_universe(con, rows, universe.SOURCE_URL, now, now)

    assert universe.stock_tickers(con, now) == ["AAPL", "BRK.B", "MMM"]
    con.close()
