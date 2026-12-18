"""Tests for axion.backfill. Alpaca is faked, so no internet or keys are needed."""

import datetime as dt
from types import SimpleNamespace

import pytest
from alpaca.data.enums import Adjustment

from axion import backfill, ingest, store

UTC = dt.UTC
START, END = dt.date(2026, 12, 14), dt.date(2026, 12, 17)
NOW = dt.datetime(2026, 12, 18, 3, 0, tzinfo=UTC)  # 10 pm on the 17th in New York
TICKERS = [f"T{number:03}" for number in range(120)]  # three batches of up to 50


@pytest.fixture
def con(tmp_path):
    connection = store.connect(tmp_path / "test.duckdb")
    yield connection
    connection.close()


def daily_bar(symbol, day):
    midnight = dt.datetime.combine(day, dt.time(), tzinfo=store.MARKET_TIMEZONE)
    return SimpleNamespace(
        symbol=symbol,
        timestamp=midnight.astimezone(UTC),
        open=10.0,
        high=11.0,
        low=9.0,
        close=10.5,
        volume=100.0,
    )


class FakeBarsClient:
    """Returns a bar per ticker per day, and can fail on a chosen request."""

    def __init__(self, days, fail_on=None, dropped_from_batches=(), never=()):
        self.days, self.fail_on = days, fail_on
        self.dropped, self.never = set(dropped_from_batches), set(never)
        self.requests = []

    def get_stock_bars(self, request):
        self.requests.append(request)
        if len(self.requests) == self.fail_on:
            raise ConnectionError("network dropped")
        symbols = [
            s
            for s in request.symbol_or_symbols
            if s not in self.never
            and not (s in self.dropped and len(request.symbol_or_symbols) > 1)
        ]
        return SimpleNamespace(
            data={s: [daily_bar(s, day) for day in self.days] for s in symbols}
        )


DAYS = [START + dt.timedelta(days=n) for n in range(4)]


def run(con, client, source="raw", adjustment=Adjustment.RAW, now=NOW):
    return backfill.backfill_source(
        con, client, TICKERS, source, adjustment, START, END, now, pause=0
    )


def test_fetches_in_batches_and_stores_every_bar(con):
    client = FakeBarsClient(DAYS)

    added, fetched = run(con, client)

    assert (added, fetched) == (120 * 4, 120)
    assert [len(r.symbol_or_symbols) for r in client.requests] == [50, 50, 20]
    assert all(r.adjustment == Adjustment.RAW for r in client.requests)
    bars = store.prices_as_of(con, NOW)
    assert {bar["source"] for bar in bars} == {"raw"}
    assert all(
        bar["available_at"] == store.daily_bar_available_at(bar["date"]) for bar in bars
    )


def test_a_stopped_backfill_resumes_without_duplicates(con):
    with pytest.raises(ConnectionError):
        run(con, FakeBarsClient(DAYS, fail_on=2))
    assert len(store.prices_as_of(con, NOW)) == 50 * 4  # only the first batch

    client = FakeBarsClient(DAYS)
    added, fetched = run(con, client)

    assert (added, fetched) == (70 * 4, 70)  # the first batch is skipped
    assert len(store.prices_as_of(con, NOW)) == 120 * 4
    assert run(con, FakeBarsClient(DAYS)) == (0, 0)  # all done: nothing fetched


def test_a_half_stored_batch_is_fetched_again_without_duplicates(con):
    # The first batch's bars were stored, but it stopped before being recorded.
    rows = [
        ingest.to_price_bar(daily_bar(t, DAYS[0]), "raw", NOW) for t in TICKERS[:50]
    ]
    store.insert_prices_bulk(con, rows)

    added, _ = run(con, FakeBarsClient(DAYS))

    assert added == 120 * 4 - 50
    assert len(store.prices_as_of(con, NOW)) == 120 * 4


def test_unfinished_bars_are_skipped(con):
    during_the_17th = dt.datetime(2026, 12, 17, 18, 0, tzinfo=UTC)  # 1 pm in New York

    run(con, FakeBarsClient(DAYS), now=during_the_17th)

    dates = {bar["date"] for bar in store.prices_as_of(con, NOW)}
    assert dates == set(DAYS[:3])


def test_sources_and_progress_are_kept_apart(con):
    run(con, FakeBarsClient(DAYS))
    snapshot = backfill.adjusted_source(dt.date(2026, 12, 18))
    added, fetched = run(con, FakeBarsClient(DAYS), snapshot, Adjustment.ALL)

    assert snapshot == "alpaca:sip:all@2026-12-18"
    assert (added, fetched) == (120 * 4, 120)


def test_requests_avoid_the_last_15_minutes(con):
    just_after_midnight = dt.datetime(2026, 12, 18, 5, 5, tzinfo=UTC)
    client = FakeBarsClient(DAYS)

    run(con, client, now=just_after_midnight)

    assert (
        client.requests[0].end.replace(tzinfo=UTC)
        <= just_after_midnight - ingest.SIP_DELAY
    )


def test_a_ticker_left_out_of_a_batch_is_fetched_on_its_own(con):
    client = FakeBarsClient(DAYS, dropped_from_batches={"T007"})

    added, _ = run(con, client)

    assert added == 120 * 4
    assert ["T007"] in [r.symbol_or_symbols for r in client.requests]


def test_a_ticker_with_no_bars_is_not_marked_done(con, capsys):
    run(con, FakeBarsClient(DAYS, never={"T007"}))

    assert "no bars for T007" in capsys.readouterr().out
    client = FakeBarsClient(DAYS)
    assert run(con, client) == (4, 1)  # only T007 is tried again


def test_a_ticker_recorded_done_but_without_bars_is_tried_again(con):
    store.insert_backfill_done(con, ["T000"], "raw", START, END, NOW)  # empty
    client = FakeBarsClient(DAYS)

    assert run(con, client) == (120 * 4, 120)
