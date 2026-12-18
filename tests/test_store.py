"""Tests for axion.store, using a temporary database file with fake data."""

import datetime as dt

import duckdb
import pytest
from pydantic import ValidationError

from axion import store
from axion.extract import NewsFacts

UTC = dt.UTC
NEW_YORK = store.MARKET_TIMEZONE
JAN_1_10AM = dt.datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


@pytest.fixture
def con(tmp_path):
    connection = store.connect(tmp_path / "test.duckdb")
    yield connection
    connection.close()


def news(**changes) -> store.NewsItem:
    fields = {
        "source": "Reuters",
        "source_id": "story-1",
        "headline": "Apple beats estimates",
        "url": "https://example.com/story-1",
        "published_at": JAN_1_10AM,
        "ingested_at": JAN_1_10AM + dt.timedelta(minutes=5),
        "time_source": "reported",
    }
    return store.NewsItem(**{**fields, **changes})


def bar(**changes) -> store.PriceBar:
    day = dt.date(2026, 12, 16)
    fields = {
        "ticker": "AAPL",
        "date": day,
        "open": 100.0,
        "high": 105.0,
        "low": 99.0,
        "close": 104.0,
        "volume": 1_000_000,
        "source": "fake",
        "available_at": store.daily_bar_available_at(day),
        "ingested_at": dt.datetime(2026, 12, 17, tzinfo=UTC),
    }
    return store.PriceBar(**{**fields, **changes})


def count(con, table: str) -> int:
    # Tests may look at raw tables to check storage. Other code must use *_as_of.
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# --- news ---


def test_headline_published_after_t_is_invisible(con):
    store.insert_news(con, news())

    assert store.news_as_of(con, JAN_1_10AM - dt.timedelta(seconds=1)) == []


def test_headline_is_visible_from_its_publication_time(con):
    store.insert_news(con, news())

    [row] = store.news_as_of(con, JAN_1_10AM)
    assert row["headline"] == "Apple beats estimates"


def test_news_rerun_inserts_no_duplicates(con):
    first_id = store.insert_news(con, news())
    # Fetched again later: only the time we stored it differs.
    second_id = store.insert_news(
        con, news(ingested_at=JAN_1_10AM + dt.timedelta(days=1))
    )

    assert first_id == second_id
    assert count(con, "news_raw") == 1


def test_news_revision_is_a_new_row_and_old_version_stays_visible(con):
    store.insert_news(con, news())
    revised_at = JAN_1_10AM + dt.timedelta(hours=2)
    store.insert_news(
        con,
        news(
            headline="Apple beats estimates, raises dividend", published_at=revised_at
        ),
    )

    assert count(con, "news_raw") == 2
    [before] = store.news_as_of(con, revised_at - dt.timedelta(minutes=1))
    [after] = store.news_as_of(con, revised_at)
    assert before["headline"] == "Apple beats estimates"
    assert after["headline"] == "Apple beats estimates, raises dividend"


def test_changed_headline_with_same_time_is_rejected(con):
    store.insert_news(con, news())

    with pytest.raises(ValueError, match="later time"):
        store.insert_news(con, news(headline="Apple misses estimates"))


def test_other_time_zones_are_stored_as_utc(con):
    india = dt.timezone(dt.timedelta(hours=5, minutes=30))
    store.insert_news(
        con, news(published_at=dt.datetime(2026, 1, 1, 15, 30, tzinfo=india))
    )

    [row] = store.news_as_of(con, JAN_1_10AM)
    assert row["published_at"] == JAN_1_10AM
    assert row["published_at"].utcoffset() == dt.timedelta(0)


def test_time_source_must_be_reported_or_estimated():
    with pytest.raises(ValidationError):
        news(time_source="guessed")


# --- prices ---


def test_todays_bar_is_not_available_before_market_close(con):
    store.insert_prices(con, [bar()])
    day = dt.date(2026, 12, 16)

    def new_york(hour, minute):
        return dt.datetime.combine(day, dt.time(hour, minute), tzinfo=NEW_YORK)

    assert store.prices_as_of(con, new_york(15, 59)) == []  # market still open
    assert store.prices_as_of(con, new_york(16, 29)) == []  # closed, not published
    assert len(store.prices_as_of(con, new_york(16, 30))) == 1


def test_close_time_follows_daylight_saving():
    # New York is 5 hours behind UTC in winter and 4 hours behind in summer.
    winter = store.daily_bar_available_at(dt.date(2026, 12, 16))
    summer = store.daily_bar_available_at(dt.date(2026, 7, 1))

    assert winter == dt.datetime(2026, 12, 16, 21, 30, tzinfo=UTC)
    assert summer == dt.datetime(2026, 7, 1, 20, 30, tzinfo=UTC)


def test_prices_rerun_inserts_no_duplicates(con):
    later = dt.datetime(2026, 12, 18, tzinfo=UTC)

    assert store.insert_prices(con, [bar()]) == 1
    assert store.insert_prices(con, [bar(ingested_at=later)]) == 0
    assert count(con, "prices") == 1


def test_price_revision_is_a_new_row(con):
    corrected_at = dt.datetime(2026, 12, 17, 14, 0, tzinfo=UTC)
    store.insert_prices(con, [bar(), bar(close=103.5, available_at=corrected_at)])

    assert count(con, "prices") == 2
    [before] = store.prices_as_of(con, corrected_at - dt.timedelta(seconds=1))
    [after] = store.prices_as_of(con, corrected_at)
    assert before["close"] == 104.0
    assert after["close"] == 103.5


def test_changed_price_with_same_time_is_rejected(con):
    store.insert_prices(con, [bar()])

    with pytest.raises(ValueError, match="later time"):
        store.insert_prices(con, [bar(close=90.0)])


# --- naive timestamps ---


@pytest.mark.parametrize("field", ["published_at", "ingested_at", "event_at"])
def test_naive_news_timestamps_are_rejected(field):
    with pytest.raises(ValidationError):
        news(**{field: dt.datetime(2026, 1, 1, 10, 0)})


@pytest.mark.parametrize("field", ["available_at", "ingested_at"])
def test_naive_price_timestamps_are_rejected(field):
    with pytest.raises(ValidationError):
        bar(**{field: dt.datetime(2026, 12, 16, 21, 30)})


@pytest.mark.parametrize("read", [store.news_as_of, store.prices_as_of])
def test_naive_as_of_time_is_rejected(con, read):
    with pytest.raises(ValueError, match="no time zone"):
        read(con, dt.datetime(2026, 1, 1))


# --- facts ---

FACTS = NewsFacts(
    is_ma_buyback_split=False,
    event_type="earnings",
    second_event_type="other",
    companies=["Apple"],
    tone="positive",
    is_fact=True,
    evidence="Apple beats estimates",
)


def test_facts_rerun_inserts_no_duplicates(con):
    news_id = store.insert_news(con, news())
    later = JAN_1_10AM + dt.timedelta(days=1)

    assert store.insert_facts(con, news_id, FACTS, "digest", "abc123", JAN_1_10AM)
    assert not store.insert_facts(con, news_id, FACTS, "digest", "abc123", later)
    # A different prompt version is a separate result, not a duplicate.
    assert store.insert_facts(con, news_id, FACTS, "digest", "def456", later)
    assert count(con, "news_facts") == 2


def test_facts_need_an_existing_headline(con):
    with pytest.raises(duckdb.ConstraintException):
        store.insert_facts(con, 999, FACTS, "digest", "abc123", JAN_1_10AM)


def test_naive_extracted_at_is_rejected(con):
    news_id = store.insert_news(con, news())

    with pytest.raises(ValueError, match="no time zone"):
        store.insert_facts(
            con, news_id, FACTS, "digest", "abc123", dt.datetime(2026, 1, 2)
        )


# --- database file ---


def test_reopening_keeps_data_and_tables(tmp_path):
    path = tmp_path / "test.duckdb"
    first = store.connect(path)
    store.insert_news(first, news())
    first.close()

    second = store.connect(path)  # creating tables again must not fail or wipe them
    assert len(store.news_as_of(second, JAN_1_10AM)) == 1
    second.close()


# --- facts_as_of ---

PUBLISHED = JAN_1_10AM
EXTRACTED = JAN_1_10AM + dt.timedelta(hours=1)


def stored_headline(con) -> int:
    return store.insert_news(con, news(published_at=PUBLISHED))


def test_fact_is_invisible_before_its_headline_was_published(con):
    # Extracted "before" publication can't happen for real, but it shows the
    # publication check works on its own.
    news_id = stored_headline(con)
    store.insert_facts(
        con, news_id, FACTS, "digest", "abc123", PUBLISHED - dt.timedelta(hours=1)
    )

    assert store.facts_as_of(con, PUBLISHED - dt.timedelta(seconds=1)) == []
    assert len(store.facts_as_of(con, PUBLISHED)) == 1


def test_fact_is_invisible_before_it_was_extracted(con):
    news_id = stored_headline(con)
    store.insert_facts(con, news_id, FACTS, "digest", "abc123", EXTRACTED)

    assert store.facts_as_of(con, EXTRACTED - dt.timedelta(seconds=1)) == []
    [row] = store.facts_as_of(con, EXTRACTED)
    assert row["status"] == "ok"
    assert row["companies"] == ["Apple"]
    assert row["headline"] == "Apple beats estimates"
    assert row["published_at"] == PUBLISHED


def test_facts_can_be_filtered_by_model_and_prompt(con):
    news_id = stored_headline(con)
    store.insert_facts(con, news_id, FACTS, "digest-a", "abc123", EXTRACTED)
    store.insert_facts(con, news_id, FACTS, "digest-a", "def456", EXTRACTED)
    store.insert_facts(con, news_id, FACTS, "digest-b", "abc123", EXTRACTED)

    assert len(store.facts_as_of(con, EXTRACTED)) == 3
    assert len(store.facts_as_of(con, EXTRACTED, model_digest="digest-a")) == 2
    assert len(store.facts_as_of(con, EXTRACTED, prompt_commit="abc123")) == 2
    only = store.facts_as_of(
        con, EXTRACTED, model_digest="digest-b", prompt_commit="abc123"
    )
    assert [row["model_digest"] for row in only] == ["digest-b"]


def test_rejected_extraction_is_stored_with_its_error(con):
    news_id = stored_headline(con)
    store.insert_facts(
        con,
        news_id,
        None,
        "digest",
        "abc123",
        EXTRACTED,
        error="Company is not in the headline",
    )

    [row] = store.facts_as_of(con, EXTRACTED)
    assert row["status"] == "rejected"
    assert row["error"] == "Company is not in the headline"
    assert row["event_type"] is None
    assert row["companies"] is None


@pytest.mark.parametrize("facts, error", [(None, None), (FACTS, "both given")])
def test_insert_facts_needs_facts_or_error(con, facts, error):
    news_id = stored_headline(con)

    with pytest.raises(ValueError, match="either facts or error"):
        store.insert_facts(
            con, news_id, facts, "digest", "abc123", EXTRACTED, error=error
        )


def test_naive_facts_as_of_time_is_rejected(con):
    with pytest.raises(ValueError, match="no time zone"):
        store.facts_as_of(con, dt.datetime(2026, 1, 1))


# --- paper-account readers: nothing from after t ---

T = JAN_1_10AM
BEFORE, AFTER = T - dt.timedelta(seconds=1), T + dt.timedelta(seconds=1)


def test_orders_as_of_hides_later_orders_and_later_status(con):
    order_id = store.insert_order(con, "AAPL", "buy", 10, T, "test", T)
    store.insert_order_event(con, order_id, "filled", AFTER, None, AFTER)

    assert store.orders_as_of(con, BEFORE) == []
    assert store.orders_as_of(con, T)[0]["status"] == "pending"
    assert store.orders_as_of(con, AFTER)[0]["status"] == "filled"


def test_fills_as_of_hides_later_fills(con):
    order_id = store.insert_order(con, "AAPL", "buy", 10, BEFORE, "test", BEFORE)
    order = {"id": order_id, "ticker": "AAPL", "side": "buy", "quantity": 10}
    store.insert_fill(con, order, 100.0, 0.0, T, T)

    assert store.fills_as_of(con, BEFORE) == []
    assert len(store.fills_as_of(con, T)) == 1


def test_cash_as_of_hides_later_movements(con):
    store.insert_cash(con, T, 100.0, "deposit", None, T)

    assert store.cash_as_of(con, BEFORE) == []
    assert store.cash_as_of(con, T)[0]["amount"] == 100.0


def test_risk_events_as_of_hides_later_events(con):
    store.insert_risk_event(con, T, "halt", "test", T)

    assert store.risk_events_as_of(con, BEFORE) == []
    assert len(store.risk_events_as_of(con, T)) == 1


def test_runs_as_of_hides_later_runs(con):
    store.insert_run(con, dt.date(2026, 1, 1), T, 100_000.0, T)

    assert store.runs_as_of(con, BEFORE) == []
    assert store.runs_as_of(con, T)[0]["equity"] == 100_000.0


def test_paper_tables_reject_naive_times(con):
    with pytest.raises(ValueError, match="no time zone"):
        store.insert_cash(con, dt.datetime(2026, 1, 1), 1.0, "deposit", None, T)


def test_old_database_file_gets_the_new_fact_columns(tmp_path):
    import duckdb

    path = tmp_path / "old.duckdb"
    old = duckdb.connect(str(path))
    # The news_facts table as it was before the two columns were added.
    old.execute(
        "CREATE TABLE news_facts (news_id BIGINT, status VARCHAR, error VARCHAR, "
        "event_type VARCHAR, companies VARCHAR[], tone VARCHAR, is_fact BOOLEAN, "
        "evidence VARCHAR, model_digest VARCHAR, prompt_commit VARCHAR, "
        "extracted_at TIMESTAMPTZ)"
    )
    old.close()

    con = store.connect(path)
    columns = {row[0] for row in con.execute("DESCRIBE news_facts").fetchall()}
    con.close()
    assert {"is_ma_buyback_split", "second_event_type"} <= columns


# --- bulk prices, filters, universe and backfill progress ---


def test_bulk_insert_adds_bars_once_and_never_overwrites(con):
    first = [bar(), bar(ticker="MSFT")]
    assert store.insert_prices_bulk(con, first) == 2
    changed = bar(close=999.0, ingested_at=dt.datetime(2026, 12, 18, tzinfo=UTC))

    assert store.insert_prices_bulk(con, first + [changed]) == 0
    assert count(con, "prices") == 2
    stored = store.prices_as_of(con, dt.datetime(2027, 1, 1, tzinfo=UTC), ["AAPL"])
    assert [row["close"] for row in stored] == [104.0]


def test_bulk_insert_drops_duplicates_within_one_batch(con):
    assert store.insert_prices_bulk(con, [bar(), bar()]) == 1
    assert store.insert_prices_bulk(con, []) == 0


def test_bulk_insert_keeps_other_sources_separate(con):
    assert store.insert_prices_bulk(con, [bar(), bar(source="other")]) == 2


def test_price_filters_only_narrow_and_never_show_the_future(con):
    days = [dt.date(2026, 12, d) for d in (14, 15, 16)]
    store.insert_prices_bulk(
        con,
        [
            bar(
                ticker=ticker,
                date=day,
                source=source,
                available_at=store.daily_bar_available_at(day),
            )
            for ticker in ("AAPL", "MSFT")
            for day in days
            for source in ("raw", "adjusted")
        ],
    )
    t = store.daily_bar_available_at(days[1])

    everything = store.prices_as_of(con, t)
    filtered = store.prices_as_of(con, t, ["AAPL"], "raw", days[1])

    assert len(everything) == 8  # 2 tickers x 2 days x 2 sources: not the 16th
    assert [(r["ticker"], r["date"], r["source"]) for r in filtered] == [
        ("AAPL", days[1], "raw")
    ]
    assert store.prices_as_of(con, t, []) == []
    assert all(row["available_at"] <= t for row in everything)


def test_copy_price_source_copies_one_source(con, tmp_path):
    store.insert_prices_bulk(con, [bar(), bar(source="other")])
    con.close()
    target = store.connect(tmp_path / "copy.duckdb")
    try:
        assert store.copy_backtest_data(target, tmp_path / "test.duckdb", "fake") == 1
        assert count(target, "prices") == 1
    finally:
        target.close()


def test_universe_as_of_returns_the_newest_snapshot_known_then(con):
    june = dt.datetime(2026, 6, 1, tzinfo=UTC)
    december = dt.datetime(2026, 12, 1, tzinfo=UTC)
    store.insert_universe(con, [{"ticker": "AAA", "name": "A"}], "wiki", june, june)
    rows = [{"ticker": "BBB", "name": "B", "sector": "Tech"}]
    store.insert_universe(con, rows, "wiki", december, december)

    assert store.universe_as_of(con, june - dt.timedelta(days=1)) == []
    assert [r["ticker"] for r in store.universe_as_of(con, june)] == ["AAA"]
    assert [r["ticker"] for r in store.universe_as_of(con, december)] == ["BBB"]


def test_universe_rejects_naive_times(con):
    with pytest.raises(ValueError):
        store.universe_as_of(con, dt.datetime(2026, 1, 1))


def test_backfill_progress_is_hidden_until_finished(con):
    start, end = dt.date(2016, 1, 4), dt.date(2026, 12, 17)
    finished = dt.datetime(2026, 12, 18, 12, tzinfo=UTC)
    store.insert_backfill_done(con, ["AAPL", "MSFT"], "raw", start, end, finished)
    store.insert_backfill_done(con, ["AAPL"], "raw", start, end, finished)  # rerun

    assert store.backfill_progress_as_of(con, finished - dt.timedelta(seconds=1)) == []
    done = store.backfill_progress_as_of(con, finished)
    assert sorted(row["ticker"] for row in done) == ["AAPL", "MSFT"]


# --- membership, index changes and flags ---


def member_rows(day, tickers, source="list"):
    return [
        {"date": day, "ticker": t, "source": source, "ingested_at": JAN_1_10AM}
        for t in tickers
    ]


def test_members_as_of_uses_the_latest_list_dated_by_then(con):
    jan, mar = dt.date(2026, 1, 2), dt.date(2026, 3, 2)
    key = ["date", "ticker", "source"]
    store.insert_bulk(con, "membership", member_rows(jan, ["AAA", "BBB"]), key)
    store.insert_bulk(con, "membership", member_rows(mar, ["BBB", "CCC"]), key)

    def at(day):
        return dt.datetime.combine(day, dt.time(12), tzinfo=UTC)

    assert store.members_as_of(con, at(jan - dt.timedelta(days=1))) == []
    assert store.members_as_of(con, at(jan)) == ["AAA", "BBB"]
    assert store.members_as_of(con, at(mar - dt.timedelta(days=1))) == ["AAA", "BBB"]
    assert store.members_as_of(con, at(mar)) == ["BBB", "CCC"]
    # From February on: the January list was still in effect, then March's.
    assert store.member_tickers_between(con, at(mar), dt.date(2026, 2, 1)) == [
        "AAA",
        "BBB",
        "CCC",
    ]
    assert store.member_tickers_between(con, at(jan), dt.date(2026, 2, 1)) == [
        "AAA",
        "BBB",
    ]
    assert store.membership_sources(con, at(jan)) == ["list"]


def test_index_changes_are_hidden_until_they_take_effect(con):
    day = dt.date(2023, 3, 15)
    row = {
        "effective_date": day,
        "added_ticker": "PODD",
        "removed_ticker": "SIVB",
        "reason": "receivership",
        "source": "wiki",
        "ingested_at": JAN_1_10AM,
    }
    key = ["effective_date", "added_ticker", "removed_ticker", "source"]
    assert store.insert_bulk(con, "index_changes", [row, row], key) == 1
    assert store.insert_bulk(con, "index_changes", [row], key) == 0

    the_day_before = dt.datetime(2023, 3, 14, 23, tzinfo=NEW_YORK)
    assert store.index_changes_as_of(con, the_day_before) == []
    on_the_day = dt.datetime(2023, 3, 15, 9, tzinfo=NEW_YORK)
    assert [
        c["removed_ticker"] for c in store.index_changes_as_of(con, on_the_day)
    ] == ["SIVB"]


def test_bulk_insert_treats_empty_key_values_as_equal(con):
    row = {
        "effective_date": dt.date(2023, 1, 3),
        "added_ticker": None,
        "removed_ticker": "XYZ",
        "reason": "",
        "source": "wiki",
        "ingested_at": JAN_1_10AM,
    }
    key = ["effective_date", "added_ticker", "removed_ticker", "source"]
    store.insert_bulk(con, "index_changes", [row], key)
    assert store.insert_bulk(con, "index_changes", [row], key) == 0


def test_tickers_with_prices_hides_bars_not_yet_available(con):
    store.insert_prices_bulk(con, [bar()])
    available = store.daily_bar_available_at(dt.date(2026, 12, 16))
    assert store.tickers_with_prices(con, available, "fake") == {"AAPL"}
    early = available - dt.timedelta(seconds=1)
    assert store.tickers_with_prices(con, early, "fake") == set()
