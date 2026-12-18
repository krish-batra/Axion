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


# --- past members and changes ---

MEMBERS = ",".join(f"T{n:03}" for n in range(497))
CSV = (
    "date,tickers\n"
    f'2014-06-02,"{MEMBERS},OLD1,OLD2,OLD3"\n'
    f'2016-01-04,"{MEMBERS},OLD1,OLD2,OLD3"\n'
    f'2017-03-20,"{MEMBERS},OLD1,OLD2,NEW1"\n'
    f'2018-01-02,"{MEMBERS},OLD1,OLD2,NEW1"\n'
)
CHANGES_PAGE = """
<table class="wikitable sortable" id="changes"><tbody>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th>
<th colspan="2">Removed</th><th rowspan="2">Reason</th><th rowspan="2">Refs</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td>March 15, 2023</td><td>PODD</td><td>Insulet</td><td>SIVB</td>
<td>SVB Financial</td><td>The FDIC placed it into receivership.</td><td>[1]</td></tr>
<tr><td>March 20, 2017</td><td>NEW1</td><td>New One</td><td>OLD3</td><td>Old Three</td>
<td>Market capitalization changes.</td><td>[2]</td></tr>
<tr><td>March 21, 2017</td><td>NEW2</td><td>New Two</td><td>OLD2</td><td>Old Two</td>
<td>Market capitalization changes.</td></tr>
<tr><td>January 18, 2019</td><td>TFX</td><td>Teleflex</td><td>PCG</td><td>PG&amp;E</td>
<td>PG&amp;E filed for bankruptcy.</td><td>[3]</td></tr>
</tbody></table>
"""


def test_parses_the_membership_csv_from_the_start_date():
    rows = universe.parse_membership(CSV)

    lists = universe.snapshots(rows)
    assert sorted(lists) == [
        dt.date(2016, 1, 4),
        dt.date(2017, 3, 20),
        dt.date(2018, 1, 2),
    ]
    assert "NEW1" in lists[dt.date(2017, 3, 20)]
    assert "OLD3" not in lists[dt.date(2017, 3, 20)]


def test_a_short_member_list_is_an_error():
    with pytest.raises(ValueError, match="Only 2 members"):
        universe.parse_membership('date,tickers\n2016-01-04,"AAA,BBB"\n')


def test_parses_the_changes_table():
    changes = universe.parse_changes(CHANGES_PAGE)

    assert changes[0] == {
        "effective_date": dt.date(2023, 3, 15),
        "added_ticker": "PODD",
        "removed_ticker": "SIVB",
        "reason": "The FDIC placed it into receivership.",
    }
    assert changes[2]["removed_ticker"] == "OLD2"  # a row without refs


def test_cross_check_reports_changes_the_list_does_not_show():
    rows = universe.parse_membership(CSV)
    changes = universe.parse_changes(CHANGES_PAGE)

    problems = universe.cross_check(rows, changes)

    # NEW1/OLD3 match. NEW2/OLD2 on 21 March 2017 aren't in the list; the
    # others are after the list ends, so they can't be checked.
    assert problems == [
        "2017-03-21: Wikipedia says NEW2 was added; the list disagrees",
        "2017-03-21: Wikipedia says OLD2 was removed; the list disagrees",
    ]


def test_changes_after_the_list_ends_extend_it():
    rows = universe.parse_membership(CSV)
    changes = universe.parse_changes(CHANGES_PAGE)

    lists = universe.snapshots(universe.extend_with_changes(rows, changes))

    assert sorted(lists) == [dt.date(2019, 1, 18), dt.date(2023, 3, 15)]
    assert "PCG" not in lists[dt.date(2019, 1, 18)]
    assert "TFX" in lists[dt.date(2019, 1, 18)]
    assert {"PODD", "TFX"} <= lists[dt.date(2023, 3, 15)]


def test_failures_are_the_bankruptcies_and_receiverships():
    changes = universe.parse_changes(CHANGES_PAGE)
    assert [c["removed_ticker"] for c in universe.failures(changes)] == ["SIVB", "PCG"]
