"""Axion's local database.

Write with the insert_* functions. Read only with the *_as_of functions,
which hide anything not yet known at a given time.

The paper-account tables (orders, order_events, fills, cash_ledger, risk_events,
runs) only ever get new rows: nothing is updated or deleted. Their times are
simulated "when it happened" times, used by as_of; recorded_at is the real time
the row was written, for auditing.
"""

import datetime as dt
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import duckdb
from pydantic import AwareDatetime, BaseModel

from axion.extract import NewsFacts
from axion.settings import Settings

# A daily price bar only exists once the US market closes at 4 pm New York time.
# The lag is a cautious guess at how long data providers take to publish it.
MARKET_TIMEZONE = ZoneInfo("America/New_York")
MARKET_CLOSE = dt.time(16, 0)
CLOSE_LAG = dt.timedelta(minutes=30)

# Columns that record when *we* stored a row. A rerun that differs only in
# these is still a duplicate.
STORED_AT_COLUMNS = {"ingested_at", "extracted_at", "finished_at", "detected_at"}

# A key includes the publication or availability time. A rerun of the same row
# is skipped, but a revision (published later) is stored as a new row.
SCHEMA = """
CREATE SEQUENCE IF NOT EXISTS news_id_seq;

CREATE TABLE IF NOT EXISTS news_raw (
    id BIGINT PRIMARY KEY DEFAULT nextval('news_id_seq'),
    source VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    headline VARCHAR NOT NULL,
    url VARCHAR,
    event_at TIMESTAMPTZ,
    published_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    time_source VARCHAR NOT NULL CHECK (time_source IN ('reported', 'estimated')),
    UNIQUE (source, source_id, published_at)
);

-- A rejected extraction keeps its error and leaves the fact columns empty.
CREATE TABLE IF NOT EXISTS news_facts (
    news_id BIGINT NOT NULL REFERENCES news_raw (id),
    status VARCHAR NOT NULL CHECK (status IN ('ok', 'rejected')),
    error VARCHAR,
    event_type VARCHAR,
    companies VARCHAR[],
    tone VARCHAR,
    is_fact BOOLEAN,
    evidence VARCHAR,
    model_digest VARCHAR NOT NULL,
    prompt_commit VARCHAR NOT NULL,
    extracted_at TIMESTAMPTZ NOT NULL,
    UNIQUE (news_id, model_digest, prompt_commit),
    CHECK ((status = 'ok') = (error IS NULL))
);

-- Added after the table was first created. IF NOT EXISTS makes this safe to
-- run on both old and new database files; old rows get NULL here.
ALTER TABLE news_facts ADD COLUMN IF NOT EXISTS is_ma_buyback_split BOOLEAN;
ALTER TABLE news_facts ADD COLUMN IF NOT EXISTS second_event_type VARCHAR;

CREATE TABLE IF NOT EXISTS prices (
    ticker VARCHAR NOT NULL,
    date DATE NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    source VARCHAR NOT NULL,
    available_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    UNIQUE (ticker, date, source, available_at)
);

CREATE SEQUENCE IF NOT EXISTS order_id_seq;

CREATE TABLE IF NOT EXISTS orders (
    id BIGINT PRIMARY KEY DEFAULT nextval('order_id_seq'),
    ticker VARCHAR NOT NULL,
    side VARCHAR NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity BIGINT NOT NULL CHECK (quantity > 0),
    decided_at TIMESTAMPTZ NOT NULL,
    reason VARCHAR NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL
);

-- An order's status changes are new rows here; the latest one counts.
CREATE TABLE IF NOT EXISTS order_events (
    order_id BIGINT NOT NULL REFERENCES orders (id),
    status VARCHAR NOT NULL CHECK (status IN ('pending', 'filled', 'cancelled')),
    happened_at TIMESTAMPTZ NOT NULL,
    reason VARCHAR,
    recorded_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    order_id BIGINT NOT NULL UNIQUE REFERENCES orders (id),
    ticker VARCHAR NOT NULL,
    side VARCHAR NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity BIGINT NOT NULL CHECK (quantity > 0),
    price DOUBLE NOT NULL,
    commission DOUBLE NOT NULL,
    filled_at TIMESTAMPTZ NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS cash_ledger (
    happened_at TIMESTAMPTZ NOT NULL,
    amount DOUBLE NOT NULL,
    kind VARCHAR NOT NULL CHECK (kind IN ('deposit', 'trade', 'commission')),
    order_id BIGINT REFERENCES orders (id),
    recorded_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_events (
    happened_at TIMESTAMPTZ NOT NULL,
    kind VARCHAR NOT NULL CHECK (kind IN ('rejected', 'cancelled', 'halt', 'resume')),
    check_name VARCHAR,
    ticker VARCHAR,
    side VARCHAR,
    quantity BIGINT,
    reason VARCHAR NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL
);

-- Index members from a named list. as_of is when the list was true (when we
-- fetched it); it says nothing about who was a member in the past.
CREATE TABLE IF NOT EXISTS universe (
    ticker VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    sector VARCHAR,
    source VARCHAR NOT NULL,
    as_of TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    UNIQUE (ticker, source, as_of)
);

-- Which ticker, source and date range the backfill has finished, so a stopped
-- backfill can continue where it left off.
CREATE TABLE IF NOT EXISTS backfill_progress (
    ticker VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL,
    UNIQUE (ticker, source, start_date, end_date)
);

-- Index members on each date a list was published for (effective dates).
CREATE TABLE IF NOT EXISTS membership (
    date DATE NOT NULL,
    ticker VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    UNIQUE (date, ticker, source)
);

-- Additions to and removals from the index, with the stated reason.
CREATE TABLE IF NOT EXISTS index_changes (
    effective_date DATE NOT NULL,
    added_ticker VARCHAR,
    removed_ticker VARCHAR,
    reason VARCHAR,
    source VARCHAR NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    UNIQUE (effective_date, added_ticker, removed_ticker, source)
);

-- Price bars that failed a data check (see quality.py).
CREATE TABLE IF NOT EXISTS data_flags (
    ticker VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    date DATE NOT NULL,
    check_name VARCHAR NOT NULL,
    detail VARCHAR NOT NULL,
    available_at TIMESTAMPTZ NOT NULL,
    detected_at TIMESTAMPTZ NOT NULL,
    UNIQUE (ticker, source, date, check_name)
);

-- One row per run_day, so a date can't be run twice or out of order.
CREATE TABLE IF NOT EXISTS runs (
    run_date DATE NOT NULL UNIQUE,
    decided_at TIMESTAMPTZ NOT NULL,
    equity DOUBLE NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL
);
"""


# AwareDatetime rejects times without a time zone, so a naive time can't be stored.
class NewsItem(BaseModel):
    source: str
    source_id: str  # the source's own ID for the story
    headline: str
    url: str | None = None
    event_at: AwareDatetime | None = None  # when it happened, if known
    published_at: AwareDatetime
    ingested_at: AwareDatetime
    time_source: Literal["reported", "estimated"]  # where published_at came from


class PriceBar(BaseModel):
    ticker: str
    date: dt.date  # the trading day
    open: float
    high: float
    low: float
    close: float
    volume: int
    source: str
    available_at: AwareDatetime
    ingested_at: AwareDatetime


def connect(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open the database file, creating it and any missing tables."""
    path = path or Settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    # Show every timestamp in UTC, whatever this computer's time zone is.
    con.execute("SET TimeZone = 'UTC'")
    con.execute(SCHEMA)
    return con


def daily_bar_available_at(day: dt.date) -> dt.datetime:
    """When a day's price bar becomes available: after that day's market close."""
    close = dt.datetime.combine(day, MARKET_CLOSE, tzinfo=MARKET_TIMEZONE)
    return (close + CLOSE_LAG).astimezone(dt.UTC)


def require_aware(t: dt.datetime) -> None:
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"Time has no time zone: {t!r}. Use e.g. tzinfo=datetime.UTC")


def store_row(
    con: duckdb.DuckDBPyConnection, table: str, row: dict, key: list[str]
) -> bool:
    """Insert a row unless it is already stored. Return True if it was inserted.

    A row with the same key but different contents is an error: a revision must
    have a later publication or availability time, so it gets a new key.
    """
    # Table and column names come from this file, never from outside data,
    # so building the SQL text from them is safe. Values are passed separately.
    compared = [column for column in row if column not in STORED_AT_COLUMNS]
    where = " AND ".join(f"{column} = ?" for column in key)
    matches = con.execute(
        f"SELECT {', '.join(compared)} FROM {table} WHERE {where}",
        [row[column] for column in key],
    ).fetchall()
    if matches:
        existing = matches[0]
        if existing != tuple(row[column] for column in compared):
            raise ValueError(
                f"{table} already has a different row for {key}: "
                f"{[row[column] for column in key]}. "
                "Store a revision with a later time instead."
            )
        return False
    placeholders = ", ".join("?" for _ in row)
    con.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({placeholders})",
        list(row.values()),
    )
    return True


def insert_news(con: duckdb.DuckDBPyConnection, item: NewsItem) -> int:
    """Store a headline if it isn't already stored, and return its id."""
    key = ["source", "source_id", "published_at"]
    store_row(con, "news_raw", item.model_dump(), key)
    (news_id,) = con.execute(
        "SELECT id FROM news_raw WHERE source = ? AND source_id = ? "
        "AND published_at = ?",
        [item.source, item.source_id, item.published_at],
    ).fetchall()[0]
    return news_id


def insert_facts(
    con: duckdb.DuckDBPyConnection,
    news_id: int,
    facts: NewsFacts | None,
    model_digest: str,
    prompt_commit: str,
    extracted_at: dt.datetime,
    error: str | None = None,
) -> bool:
    """Store the extractor's result for one headline. Return True if new.

    Pass facts for a successful extraction, or error (and facts=None) for a
    rejected one, so failures are recorded instead of disappearing.
    """
    require_aware(extracted_at)
    if (facts is None) == (error is None):
        raise ValueError("Pass either facts or error, not both or neither")
    fields = facts.model_dump() if facts else dict.fromkeys(NewsFacts.model_fields)
    row = {
        "news_id": news_id,
        "status": "ok" if facts else "rejected",
        "error": error,
        **fields,
        "model_digest": model_digest,
        "prompt_commit": prompt_commit,
        "extracted_at": extracted_at,
    }
    return store_row(
        con, "news_facts", row, ["news_id", "model_digest", "prompt_commit"]
    )


def insert_prices(con: duckdb.DuckDBPyConnection, bars: list[PriceBar]) -> int:
    """Store price bars that aren't already stored. Return how many were new."""
    key = ["ticker", "date", "source", "available_at"]
    return sum(store_row(con, "prices", bar.model_dump(), key) for bar in bars)


def fetch_dicts(result: duckdb.DuckDBPyConnection) -> list[dict]:
    names = [column[0] for column in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def news_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Headlines published by time t, each in its latest version as of t."""
    require_aware(t)
    # QUALIFY keeps one row per story: the most recently published version.
    return fetch_dicts(
        con.execute(
            """
            SELECT * FROM news_raw
            WHERE published_at <= ?
            QUALIFY row_number() OVER (
                PARTITION BY source, source_id ORDER BY published_at DESC
            ) = 1
            ORDER BY published_at, id
            """,
            [t],
        )
    )


def facts_as_of(
    con: duckdb.DuckDBPyConnection,
    t: dt.datetime,
    model_digest: str | None = None,
    prompt_commit: str | None = None,
) -> list[dict]:
    """Extraction results known at time t, with their headlines.

    A result is known only once its headline was published and it was
    extracted. Rejected results are included, with status 'rejected'.
    Give model_digest or prompt_commit to keep only that version's results.
    """
    require_aware(t)
    conditions = ["n.published_at <= ?", "f.extracted_at <= ?"]
    values = [t, t]
    if model_digest is not None:
        conditions.append("f.model_digest = ?")
        values.append(model_digest)
    if prompt_commit is not None:
        conditions.append("f.prompt_commit = ?")
        values.append(prompt_commit)
    return fetch_dicts(
        con.execute(
            f"""
            SELECT f.*, n.source, n.source_id, n.headline, n.published_at
            FROM news_facts f JOIN news_raw n ON n.id = f.news_id
            WHERE {" AND ".join(conditions)}
            ORDER BY n.published_at, f.news_id, f.extracted_at
            """,
            values,
        )
    )


def prices_as_of(
    con: duckdb.DuckDBPyConnection,
    t: dt.datetime,
    tickers: list[str] | None = None,
    source: str | None = None,
    start: dt.date | None = None,
) -> list[dict]:
    """Price bars available by time t, each in its latest version as of t.

    tickers, source and start (earliest date) only narrow the result. Nothing
    from after t is ever returned, whatever the filters.
    """
    require_aware(t)
    conditions, values = ["available_at <= ?"], [t]
    if tickers is not None:
        conditions.append("list_contains(?, ticker)")
        values.append(list(tickers))
    if source is not None:
        conditions.append("source = ?")
        values.append(source)
    if start is not None:
        conditions.append("date >= ?")
        values.append(start)
    return fetch_dicts(
        con.execute(
            f"""
            SELECT * FROM prices
            WHERE {" AND ".join(conditions)}
            QUALIFY row_number() OVER (
                PARTITION BY ticker, date, source ORDER BY available_at DESC
            ) = 1
            ORDER BY ticker, date, source
            """,
            values,
        )
    )


def insert_bulk(
    con: duckdb.DuckDBPyConnection, table: str, rows: list[dict], key: list[str]
) -> int:
    """Store many rows at once. Return how many were new.

    A row whose key already has a stored version is left alone, so a rerun
    adds nothing and nothing is ever overwritten. Table and column names come
    from this file, never from outside data.
    """
    if not rows:
        return 0
    import pandas as pd

    frame = pd.DataFrame(rows)
    columns = list(frame.columns)
    # Dates arrive as Python dates; cast so they compare with DATE columns.
    dates = ("date", "effective_date", "start_date", "end_date")

    def incoming(column: str) -> str:
        # Dates arrive as Python dates; cast so they compare with DATE columns.
        name = f"i.{column}"
        return f"CAST({name} AS DATE)" if column in dates else name

    select = ", ".join(incoming(column) for column in columns)
    match = " AND ".join(
        f"t.{column} IS NOT DISTINCT FROM {incoming(column)}" for column in key
    )
    (before,) = con.execute(f"SELECT count(*) FROM {table}").fetchall()[0]
    con.register("incoming_rows", frame)
    try:
        con.execute(
            f"""
            INSERT INTO {table} ({", ".join(columns)})
            SELECT DISTINCT ON ({", ".join(incoming(column) for column in key)})
                   {select}
            FROM incoming_rows i
            WHERE NOT EXISTS (SELECT 1 FROM {table} t WHERE {match})
            """
        )
    finally:
        con.unregister("incoming_rows")
    (after,) = con.execute(f"SELECT count(*) FROM {table}").fetchall()[0]
    return after - before


def insert_prices_bulk(con: duckdb.DuckDBPyConnection, bars: list[PriceBar]) -> int:
    """Store many bars at once. Return how many were new.

    A bar whose ticker, date and source already has a stored version is left
    alone: changes to stored bars are revisions, and only the daily ingest adds
    those. So a rerun adds nothing, and nothing is ever overwritten.
    """
    rows = [bar.model_dump() for bar in bars]
    return insert_bulk(con, "prices", rows, ["ticker", "date", "source"])


def copy_backtest_data(
    con: duckdb.DuckDBPyConnection, from_path: Path, source: str
) -> int:
    """Copy one price source, with its data flags, and the index history.

    Used to give each backtest its own file, so it can't touch the live account.
    Returns how many price bars were copied.
    """
    path = str(from_path).replace("'", "''")
    con.execute(f"ATTACH '{path}' AS live (READ_ONLY)")
    try:
        for table, where in [
            ("prices", "source = ?"),
            ("data_flags", "source = ?"),
            ("membership", "TRUE OR ? IS NULL"),
            ("index_changes", "TRUE OR ? IS NULL"),
        ]:
            con.execute(
                f"INSERT INTO {table} SELECT * FROM live.{table} WHERE {where}",
                [source],
            )
    finally:
        con.execute("DETACH live")
    (copied,) = con.execute(
        "SELECT count(*) FROM prices WHERE source = ?", [source]
    ).fetchall()[0]
    return copied


# --- paper account: writes ---


def insert_row(con: duckdb.DuckDBPyConnection, table: str, row: dict) -> None:
    """Add one row. Table and column names come from this file only."""
    for value in row.values():
        if isinstance(value, dt.datetime):
            require_aware(value)
    placeholders = ", ".join("?" for _ in row)
    con.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({placeholders})",
        list(row.values()),
    )


def insert_order(
    con, ticker: str, side: str, quantity: int, decided_at, reason: str, now
) -> int:
    """Store a new order, marked pending from its decision time. Return its id."""
    require_aware(decided_at)
    require_aware(now)
    (order_id,) = con.execute(
        "INSERT INTO orders (ticker, side, quantity, decided_at, reason, recorded_at) "
        "VALUES (?, ?, ?, ?, ?, ?) RETURNING id",
        [ticker, side, quantity, decided_at, reason, now],
    ).fetchall()[0]
    insert_order_event(con, order_id, "pending", decided_at, None, now)
    return order_id


def insert_order_event(
    con, order_id: int, status: str, happened_at, reason: str | None, now
) -> None:
    insert_row(
        con,
        "order_events",
        {
            "order_id": order_id,
            "status": status,
            "happened_at": happened_at,
            "reason": reason,
            "recorded_at": now,
        },
    )


def insert_fill(con, order: dict, price: float, commission: float, filled_at, now):
    insert_row(
        con,
        "fills",
        {
            "order_id": order["id"],
            "ticker": order["ticker"],
            "side": order["side"],
            "quantity": order["quantity"],
            "price": price,
            "commission": commission,
            "filled_at": filled_at,
            "recorded_at": now,
        },
    )


def insert_cash(con, happened_at, amount: float, kind: str, order_id, now) -> None:
    insert_row(
        con,
        "cash_ledger",
        {
            "happened_at": happened_at,
            "amount": amount,
            "kind": kind,
            "order_id": order_id,
            "recorded_at": now,
        },
    )


def insert_risk_event(
    con,
    happened_at,
    kind: str,
    reason: str,
    now,
    check_name: str | None = None,
    ticker: str | None = None,
    side: str | None = None,
    quantity: int | None = None,
) -> None:
    insert_row(
        con,
        "risk_events",
        {
            "happened_at": happened_at,
            "kind": kind,
            "check_name": check_name,
            "ticker": ticker,
            "side": side,
            "quantity": quantity,
            "reason": reason,
            "recorded_at": now,
        },
    )


def insert_run(con, run_date: dt.date, decided_at, equity: float, now) -> None:
    insert_row(
        con,
        "runs",
        {
            "run_date": run_date,
            "decided_at": decided_at,
            "equity": equity,
            "recorded_at": now,
        },
    )


# --- paper account: reads ---


def orders_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Orders decided by t, each with its latest status as of t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            """
            SELECT o.*, e.status, e.happened_at AS status_at,
                   e.reason AS status_reason
            FROM orders o JOIN order_events e ON e.order_id = o.id
            WHERE o.decided_at <= ? AND e.happened_at <= ?
            QUALIFY row_number() OVER (
                PARTITION BY o.id ORDER BY e.happened_at DESC, e.recorded_at DESC
            ) = 1
            ORDER BY o.id
            """,
            [t, t],
        )
    )


def fills_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Fills that happened by t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            "SELECT * FROM fills WHERE filled_at <= ? ORDER BY filled_at, order_id",
            [t],
        )
    )


def cash_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Cash movements that happened by t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            "SELECT * FROM cash_ledger WHERE happened_at <= ? ORDER BY happened_at",
            [t],
        )
    )


def risk_events_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Rejections, cancellations, halts and resumes that happened by t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            "SELECT * FROM risk_events WHERE happened_at <= ? ORDER BY happened_at",
            [t],
        )
    )


def runs_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """run_day runs decided by t, oldest first."""
    require_aware(t)
    return fetch_dicts(
        con.execute("SELECT * FROM runs WHERE decided_at <= ? ORDER BY run_date", [t])
    )


# --- universe and backfill progress ---


def insert_universe(con, rows: list[dict], source: str, as_of, now) -> int:
    """Store one snapshot of an index's members. Return how many were new."""
    require_aware(as_of)
    added = 0
    for row in rows:
        record = {
            "ticker": row["ticker"],
            "name": row["name"],
            "sector": row.get("sector"),
            "source": source,
            "as_of": as_of,
            "ingested_at": now,
        }
        added += store_row(con, "universe", record, ["ticker", "source", "as_of"])
    return added


def universe_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """The newest universe snapshot taken by time t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            """
            SELECT * FROM universe
            WHERE as_of = (SELECT max(as_of) FROM universe WHERE as_of <= ?)
            ORDER BY ticker
            """,
            [t],
        )
    )


def insert_backfill_done(con, tickers, source, start, end, now) -> None:
    require_aware(now)
    for ticker in tickers:
        store_row(
            con,
            "backfill_progress",
            {
                "ticker": ticker,
                "source": source,
                "start_date": start,
                "end_date": end,
                "finished_at": now,
            },
            ["ticker", "source", "start_date", "end_date"],
        )


def backfill_progress_as_of(
    con: duckdb.DuckDBPyConnection, t: dt.datetime
) -> list[dict]:
    """Backfill pieces finished by time t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            "SELECT * FROM backfill_progress WHERE finished_at <= ? ORDER BY ticker",
            [t],
        )
    )


def tickers_with_prices(con: duckdb.DuckDBPyConnection, t: dt.datetime, source: str):
    """Tickers that have at least one bar from this source available by t."""
    require_aware(t)
    rows = con.execute(
        "SELECT DISTINCT ticker FROM prices WHERE available_at <= ? AND source = ?",
        [t, source],
    ).fetchall()
    return {ticker for (ticker,) in rows}


# --- index history and data flags ---


def market_day(t: dt.datetime) -> dt.date:
    return t.astimezone(MARKET_TIMEZONE).date()


def members_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[str]:
    """The index members in effect on t's day, from the latest list dated by then.

    Lists are dated by when changes took effect, which is after they were
    announced, so a list is never known before its date.
    """
    require_aware(t)
    rows = con.execute(
        """
        SELECT ticker FROM membership
        WHERE date = (SELECT max(date) FROM membership WHERE date <= ?)
        ORDER BY ticker
        """,
        [market_day(t)],
    ).fetchall()
    return sorted({ticker for (ticker,) in rows})


def membership_sources(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[str]:
    """Where the member lists in effect by t's day came from."""
    require_aware(t)
    rows = con.execute(
        "SELECT DISTINCT source FROM membership WHERE date <= ? ORDER BY source",
        [market_day(t)],
    ).fetchall()
    return [source for (source,) in rows]


def member_tickers_between(
    con: duckdb.DuckDBPyConnection, t: dt.datetime, start: dt.date
) -> list[str]:
    """Every ticker that was a member at some point from start to t's day."""
    require_aware(t)
    first = con.execute(
        "SELECT max(date) FROM membership WHERE date <= ?", [start]
    ).fetchall()[0][0]
    rows = con.execute(
        "SELECT DISTINCT ticker FROM membership WHERE date >= ? AND date <= ?",
        [first or start, market_day(t)],
    ).fetchall()
    return sorted(ticker for (ticker,) in rows)


def index_changes_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Index changes that had taken effect by t's day."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            """
            SELECT * FROM index_changes WHERE effective_date <= ?
            ORDER BY effective_date, removed_ticker
            """,
            [market_day(t)],
        )
    )


def flags_as_of(
    con: duckdb.DuckDBPyConnection,
    t: dt.datetime,
    source: str,
    tickers: list[str] | None = None,
    start: dt.date | None = None,
) -> list[dict]:
    """Data flags on bars available by t (optionally only some tickers, from start)."""
    require_aware(t)
    conditions, values = ["available_at <= ?", "source = ?"], [t, source]
    if tickers is not None:
        conditions.append("list_contains(?, ticker)")
        values.append(list(tickers))
    if start is not None:
        conditions.append("date >= ?")
        values.append(start)
    return fetch_dicts(
        con.execute(
            f"""
            SELECT * FROM data_flags WHERE {" AND ".join(conditions)}
            ORDER BY ticker, date, check_name
            """,
            values,
        )
    )
