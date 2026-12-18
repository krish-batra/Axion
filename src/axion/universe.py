"""The universe: the stocks a backtest may trade.

Source: Wikipedia's "List of S&P 500 companies" (its table of current members),
plus SPY, an exchange-traded fund that tracks the index, as the benchmark.

This is today's list, so it has survivorship bias: companies that were in the
index in 2017 but were later removed (often because their share price fell)
are missing. A strategy that picks stocks from this list is choosing among
companies we already know survived, which flatters its results. Reports for
such strategies are marked SURVIVORSHIP-BIASED.

Run: uv run python -m axion.universe
"""

import datetime as dt
from html.parser import HTMLParser

import httpx

from axion import store

SOURCE_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BENCHMARK = "SPY"
# A generic name: Wikipedia asks automated clients to identify themselves, and
# nothing personal is sent.
USER_AGENT = "axion-research/0.1 (personal research tool)"


class ConstituentsParser(HTMLParser):
    """Collect the rows of the table with id="constituents" as lists of cell text."""

    def __init__(self):
        super().__init__()
        self.depth = 0  # how many <table> tags deep inside the constituents table
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table" and (self.depth or dict(attrs).get("id") == "constituents"):
            self.depth += 1
        elif self.depth == 1 and tag == "tr":
            self.rows.append([])
        elif self.depth == 1 and tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
        elif self.depth == 1 and tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def parse_constituents(html: str) -> list[dict]:
    """Ticker, name and sector of each member, from the Wikipedia page's HTML."""
    parser = ConstituentsParser()
    parser.feed(html)
    header, *rows = [row for row in parser.rows if row]
    if not rows:
        raise ValueError("No constituents table found on the page")
    try:
        columns = [header.index(name) for name in ("Symbol", "Security", "GICS Sector")]
    except ValueError as error:
        raise ValueError(f"The table's columns have changed: {header}") from error
    members = []
    for row in rows:
        ticker, name, sector = (row[index] for index in columns)
        members.append({"ticker": ticker, "name": name, "sector": sector})
    tickers = [member["ticker"] for member in members]
    if len(set(tickers)) != len(tickers):
        raise ValueError("The table lists a ticker twice")
    return members


def fetch_universe() -> list[dict]:
    response = httpx.get(
        SOURCE_URL,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=30,
    )
    response.raise_for_status()
    members = parse_constituents(response.text)
    return members + [
        {"ticker": BENCHMARK, "name": "SPDR S&P 500 ETF Trust", "sector": "ETF"}
    ]


def stock_tickers(con, t: dt.datetime) -> list[str]:
    """The universe's stocks at time t, without the benchmark fund."""
    return [
        row["ticker"]
        for row in store.universe_as_of(con, t)
        if row["ticker"] != BENCHMARK
    ]


def main() -> None:
    now = dt.datetime.now(dt.UTC)
    members = fetch_universe()
    con = store.connect()
    try:
        added = store.insert_universe(con, members, SOURCE_URL, now, now)
    finally:
        con.close()
    print(f"Stored {added} tickers ({len(members) - 1} stocks plus {BENCHMARK})")
    print(f"Source: {SOURCE_URL}")


if __name__ == "__main__":
    main()
