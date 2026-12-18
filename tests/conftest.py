"""Shared fake data for the paper-trading tests. pytest loads this automatically."""

import datetime as dt

import pytest

from axion import risk, store
from axion.extract import NewsFacts
from axion.ingest import PRICE_SOURCE

UTC = dt.UTC
# Monday 14 to Thursday 17 December 2026: four trading days.
MON, TUE, WED, THU = (dt.date(2026, 12, day) for day in (14, 15, 16, 17))
DIGEST, COMMIT = "digest", "commit"
TEST_CONFIG = """
[paper]
starting_cash = 100000
commission_per_order = 1.0
slippage_bps = 10

[risk]
allowlist = ["AAPL", "MSFT", "NVDA"]
max_position_pct = 10
max_open_positions = 2
daily_loss_limit_pct = 2
order_size_pct = 5
"""


def close_of(day: dt.date) -> dt.datetime:
    """The decision time for a day: when its bar becomes available."""
    return store.daily_bar_available_at(day)


@pytest.fixture
def con(tmp_path):
    connection = store.connect(tmp_path / "test.duckdb")
    yield connection
    connection.close()


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "axion.toml"
    path.write_text(TEST_CONFIG, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def halt_path(tmp_path, monkeypatch):
    """Every test gets its own kill-switch file, never the real data/HALT."""
    path = tmp_path / "HALT"
    monkeypatch.setattr(risk, "HALT_PATH", path)
    return path


def add_bar(
    con, ticker: str, day: dt.date, open_: float, close: float, source=PRICE_SOURCE
) -> None:
    store.insert_prices(
        con,
        [
            store.PriceBar(
                ticker=ticker,
                date=day,
                open=open_,
                high=max(open_, close),
                low=min(open_, close),
                close=close,
                volume=1_000_000,
                source=source,
                available_at=close_of(day),
                ingested_at=close_of(day),
            )
        ],
    )


def add_fact(
    con,
    headline: str,
    published_at: dt.datetime,
    companies: list[str],
    tone: str = "positive",
    event_type: str = "earnings",
    is_fact: bool = True,
    extracted_at: dt.datetime | None = None,
) -> None:
    news_id = store.insert_news(
        con,
        store.NewsItem(
            source="fake",
            source_id=headline,
            headline=headline,
            published_at=published_at,
            ingested_at=published_at,
            time_source="reported",
        ),
    )
    facts = NewsFacts(
        is_ma_buyback_split=event_type == "corporate_action",
        event_type=event_type,
        second_event_type="other",
        companies=companies,
        tone=tone,
        is_fact=is_fact,
        evidence=headline,
    )
    store.insert_facts(
        con, news_id, facts, DIGEST, COMMIT, extracted_at or published_at
    )
