"""The universe: which stocks were in the S&P 500, today and on past dates.

Three free sources, none of them official (S&P sells the official history):
- Today's members: Wikipedia's "List of S&P 500 companies", plus SPY, an
  exchange-traded fund that tracks the index, as the benchmark.
- Past members: the MIT-licensed GitHub dataset fja05680/sp500, a list of the
  members on every date since 1996. Up to 2019 it comes from data accompanying
  Andreas Clenow's book "Trading Evolved"; since then its maintainer updates it
  by hand from Wikipedia and news reports.
- Changes, with reasons: Wikipedia's "Historical components of the S&P 500".
  Used to cross-check the GitHub list, to extend it past its last date, and to
  find companies removed because they failed.

Picking stocks from today's list alone has survivorship bias: companies removed
since (often after their price fell) are missing, which flatters results.
Using the members on each past date removes most of that bias.

Run: uv run python -m axion.universe
"""

import csv
import datetime as dt
import io
import re
from html.parser import HTMLParser

import httpx

from axion import store

SOURCE_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
MEMBERSHIP_REPO = "fja05680/sp500"
MEMBERSHIP_FILE = "S&P 500 Historical Components & Changes (Updated).csv"
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
CHANGES_SOURCE = "wikipedia:historical-components"
# Lists before this aren't needed: prices start in 2016, and a year of history
# is the most any strategy looks back.
MEMBERSHIP_START = dt.date(2015, 1, 1)
# Removal reasons that mean the shareholders were (or may have been) wiped out.
FAILURE_PATTERN = re.compile(
    r"bankrupt|chapter 11|receivership|insolven", re.IGNORECASE
)
BENCHMARK = "SPY"
# A generic name: Wikipedia asks automated clients to identify themselves, and
# nothing personal is sent.
USER_AGENT = "axion-research/0.1 (personal research tool)"


class TableParser(HTMLParser):
    """Collect the rows of the table with a given id as lists of cell text."""

    def __init__(self, table_id: str):
        super().__init__()
        self.table_id = table_id
        self.depth = 0  # how many <table> tags deep inside the constituents table
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table" and (self.depth or dict(attrs).get("id") == self.table_id):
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
    parser = TableParser("constituents")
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


def get(url: str, **options) -> httpx.Response:
    response = httpx.get(
        url,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=60,
        **options,
    )
    response.raise_for_status()
    return response


def fetch_universe() -> list[dict]:
    members = parse_constituents(get(SOURCE_URL).text)
    return members + [
        {"ticker": BENCHMARK, "name": "SPDR S&P 500 ETF Trust", "sector": "ETF"}
    ]


# --- past members and changes ---


def parse_membership(text: str, start: dt.date = MEMBERSHIP_START) -> list[dict]:
    """Rows of (date, ticker) from the GitHub CSV, from start on.

    Each CSV line is a date and the full member list from that date on.
    """
    reader = csv.reader(io.StringIO(text))
    if next(reader, None) != ["date", "tickers"]:
        raise ValueError("The membership file's columns have changed")
    rows = []
    for date_text, tickers in reader:
        day = dt.date.fromisoformat(date_text)
        if day < start:
            continue
        members = [ticker.strip() for ticker in tickers.split(",") if ticker.strip()]
        if len(members) < 480:
            raise ValueError(f"Only {len(members)} members listed on {day}")
        rows += [{"date": day, "ticker": ticker} for ticker in sorted(set(members))]
    return rows


def parse_changes(html: str) -> list[dict]:
    """Rows of Wikipedia's changes table: date, tickers added and removed, reason."""
    parser = TableParser("changes")
    parser.feed(html)
    changes = []
    for row in parser.rows[2:]:  # two header rows
        if not row:
            continue
        if len(row) < 6:
            raise ValueError(f"Unexpected changes row: {row}")
        date_text, added, _, removed, _, reason = row[:6]
        changes.append(
            {
                "effective_date": dt.datetime.strptime(date_text, "%B %d, %Y").date(),
                "added_ticker": added or None,
                "removed_ticker": removed or None,
                "reason": reason,
            }
        )
    if not changes:
        raise ValueError("No changes table found on the page")
    return changes


def snapshots(rows: list[dict]) -> dict[dt.date, set[str]]:
    lists: dict[dt.date, set[str]] = {}
    for row in rows:
        lists.setdefault(row["date"], set()).add(row["ticker"])
    return lists


def members_on(lists: dict[dt.date, set[str]], day: dt.date) -> set[str]:
    dates = [date for date in lists if date <= day]
    return lists[max(dates)] if dates else set()


def cross_check(rows: list[dict], changes: list[dict]) -> list[str]:
    """Where Wikipedia's changes disagree with the GitHub list, as messages.

    Only changes from the list's first to its last date can be checked. Wikipedia
    and the list sometimes date the same change a day or two apart, so a change
    counts as matching if it shows up within 5 days.
    """
    lists = snapshots(rows)
    first, last = min(lists), max(lists)
    problems = []
    for change in changes:
        day = change["effective_date"]
        if not first < day <= last:
            continue
        window = [day + dt.timedelta(days=n) for n in range(-5, 6)]
        for ticker, should_be_in in [
            (change["added_ticker"], True),
            (change["removed_ticker"], False),
        ]:
            if ticker is None:
                continue
            if not any(
                (ticker in members_on(lists, d)) == should_be_in for d in window
            ):
                verb = "added" if should_be_in else "removed"
                problems.append(
                    f"{day}: Wikipedia says {ticker} was {verb}; the list disagrees"
                )
    return problems


def extend_with_changes(rows: list[dict], changes: list[dict]) -> list[dict]:
    """New lists for changes Wikipedia shows after the GitHub list's last date."""
    lists = snapshots(rows)
    last = max(lists)
    members = set(lists[last])
    extra = []
    for day in sorted(
        {c["effective_date"] for c in changes if c["effective_date"] > last}
    ):
        for change in [c for c in changes if c["effective_date"] == day]:
            members.discard(change["removed_ticker"])
            if change["added_ticker"]:
                members.add(change["added_ticker"])
        extra += [{"date": day, "ticker": ticker} for ticker in sorted(members)]
    return extra


def failures(changes: list[dict]) -> list[dict]:
    """Removals whose stated reason is a bankruptcy or a failure."""
    return [
        change
        for change in changes
        if change["removed_ticker"] and FAILURE_PATTERN.search(change["reason"])
    ]


def fetch_membership() -> tuple[str, list[dict]]:
    """The GitHub list, and a source name that pins the exact commit fetched."""
    commits = get(
        f"https://api.github.com/repos/{MEMBERSHIP_REPO}/commits",
        params={"path": MEMBERSHIP_FILE, "per_page": 1},
    ).json()
    sha = commits[0]["sha"]
    url = (
        f"https://raw.githubusercontent.com/{MEMBERSHIP_REPO}/{sha}/"
        + MEMBERSHIP_FILE.replace("&", "%26").replace(" ", "%20")
    )
    return f"github:{MEMBERSHIP_REPO}@{sha[:10]}", parse_membership(get(url).text)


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
    source, history = fetch_membership()
    changes = parse_changes(get(CHANGES_URL).text)
    extra = extend_with_changes(history, changes)
    problems = cross_check(history, changes)

    con = store.connect()
    try:
        added = store.insert_universe(con, members, SOURCE_URL, now, now)
        stored = store.insert_bulk(
            con,
            "membership",
            [{**row, "source": source, "ingested_at": now} for row in history]
            + [
                {
                    **row,
                    "source": f"{CHANGES_SOURCE}:after-{max(snapshots(history))}",
                    "ingested_at": now,
                }
                for row in extra
            ],
            ["date", "ticker", "source"],
        )
        store.insert_bulk(
            con,
            "index_changes",
            [
                {**change, "source": CHANGES_SOURCE, "ingested_at": now}
                for change in changes
            ],
            ["effective_date", "added_ticker", "removed_ticker", "source"],
        )
    finally:
        con.close()

    lists = snapshots(history + extra)
    latest = lists[max(lists)]
    today = {member["ticker"] for member in members} - {BENCHMARK}
    print(
        f"Today's list: stored {added} new tickers ({len(today)} stocks plus {BENCHMARK})"
    )
    print(f"Past members: {source}, {len(snapshots(history))} lists from")
    print(
        f"  {min(snapshots(history))} to {max(snapshots(history))}; {stored} new rows"
    )
    print(
        f"Wikipedia changes: {len(changes)}; {len(extra) and len(snapshots(extra))} lists added after the GitHub list ends"
    )
    print(
        f"Newest list vs today's Wikipedia list: {len(latest - today)} only in ours, {len(today - latest)} only in Wikipedia's"
    )
    for ticker in sorted(latest ^ today):
        print(f"  {ticker}: {'ours only' if ticker in latest else 'Wikipedia only'}")
    print(f"Cross-check, {len(problems)} disagreements:")
    for problem in problems:
        print(f"  {problem}")
    print("Removed as bankruptcies or failures:")
    for change in failures(changes):
        print(
            f"  {change['effective_date']} {change['removed_ticker']}: {change['reason']}"
        )


if __name__ == "__main__":
    main()
