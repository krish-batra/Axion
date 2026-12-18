"""Axion's local database.

Write with insert_news, insert_facts and insert_prices. Read only with
news_as_of, facts_as_of and prices_as_of, which hide anything not yet known at
a given time.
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
STORED_AT_COLUMNS = {"ingested_at", "extracted_at"}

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
    existing = con.execute(
        f"SELECT {', '.join(compared)} FROM {table} WHERE {where}",
        [row[column] for column in key],
    ).fetchone()
    if existing is not None:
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
    ).fetchone()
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


def prices_as_of(con: duckdb.DuckDBPyConnection, t: dt.datetime) -> list[dict]:
    """Price bars available by time t, each in its latest version as of t."""
    require_aware(t)
    return fetch_dicts(
        con.execute(
            """
            SELECT * FROM prices
            WHERE available_at <= ?
            QUALIFY row_number() OVER (
                PARTITION BY ticker, date, source ORDER BY available_at DESC
            ) = 1
            ORDER BY ticker, date, source
            """,
            [t],
        )
    )
