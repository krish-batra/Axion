"""Tests for axion.ingest. Alpaca is faked, so no internet or keys are needed."""

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import pytest
from alpaca.data.enums import Adjustment, DataFeed

from axion import ingest, store

UTC = dt.UTC
DEC_16 = dt.date(2026, 12, 16)
DEC_17 = dt.date(2026, 12, 17)
AFTER_DEC_17_CLOSE = dt.datetime(2026, 12, 18, 3, 0, tzinfo=UTC)  # 10 pm in New York


@pytest.fixture
def con(tmp_path):
    connection = store.connect(tmp_path / "test.duckdb")
    yield connection
    connection.close()


def article(**changes):
    fields = {
        "id": 145610623,
        "headline": "Apple and Micron sign memory deal",
        "url": "https://example.com/1",
        "created_at": dt.datetime(2026, 12, 16, 16, 1, tzinfo=UTC),
        "updated_at": dt.datetime(2026, 12, 16, 16, 1, tzinfo=UTC),
        "source": "benzinga",
        "symbols": ["AAPL"],
    }
    return SimpleNamespace(**{**fields, **changes})


def daily_bar(day: dt.date, close=100.0, symbol="AAPL"):
    midnight = dt.datetime.combine(day, dt.time(), tzinfo=store.MARKET_TIMEZONE)
    return SimpleNamespace(
        symbol=symbol,
        timestamp=midnight.astimezone(UTC),
        open=99.0,
        high=101.0,
        low=98.0,
        close=close,
        volume=1_000_000.0,
    )


class FakeNewsClient:
    def __init__(self, articles):
        self.articles = articles
        self.requests = []

    def get_news(self, request):
        self.requests.append(request)
        return SimpleNamespace(data={"news": self.articles})


class FakeBarsClient:
    def __init__(self, bars):
        self.bars = bars
        self.requests = []

    def get_stock_bars(self, request):
        self.requests.append(request)
        by_symbol = {}
        for bar in self.bars:
            by_symbol.setdefault(bar.symbol, []).append(bar)
        return SimpleNamespace(data=by_symbol)


def fetch_news(con, client, now=AFTER_DEC_17_CLOSE):
    return ingest.ingest_news(con, client, ["AAPL"], DEC_16, DEC_17, now)


def fetch_prices(con, client, now=AFTER_DEC_17_CLOSE):
    return ingest.ingest_prices(con, client, ["AAPL"], DEC_16, DEC_17, now)


# --- news ---


def test_news_is_stored_with_alpaca_fields(con):
    assert fetch_news(con, FakeNewsClient([article()])) == 1

    [row] = store.news_as_of(con, AFTER_DEC_17_CLOSE)
    assert row["source"] == "alpaca:benzinga"
    assert row["source_id"] == "145610623"
    assert row["published_at"] == dt.datetime(2026, 12, 16, 16, 1, tzinfo=UTC)
    assert row["ingested_at"] == AFTER_DEC_17_CLOSE
    assert row["time_source"] == "reported"


def test_news_is_invisible_before_it_was_published(con):
    fetch_news(con, FakeNewsClient([article()]))

    assert store.news_as_of(con, dt.datetime(2026, 12, 16, 16, 0, tzinfo=UTC)) == []


def test_story_edited_before_first_fetch_uses_its_update_time(con):
    edited_at = dt.datetime(2026, 12, 16, 18, 0, tzinfo=UTC)
    fetch_news(con, FakeNewsClient([article(updated_at=edited_at)]))

    # The text we got was written at 18:00, so it is invisible until then.
    assert store.news_as_of(con, edited_at - dt.timedelta(seconds=1)) == []
    [row] = store.news_as_of(con, edited_at)
    assert row["published_at"] == edited_at


def test_news_request_covers_whole_new_york_days(con):
    client = FakeNewsClient([])
    fetch_news(con, client)

    [request] = client.requests
    assert request.symbols == "AAPL"
    # Midnight in New York is 05:00 UTC in December.
    assert request.start == dt.datetime(2026, 12, 16, 5, 0, tzinfo=UTC)
    assert request.end == dt.datetime(2026, 12, 18, 4, 59, 59, tzinfo=UTC)


def test_news_rerun_adds_nothing(con):
    client = FakeNewsClient([article()])
    fetch_news(con, client)

    assert fetch_news(con, client, now=AFTER_DEC_17_CLOSE + dt.timedelta(hours=1)) == 0
    assert len(store.news_as_of(con, AFTER_DEC_17_CLOSE + dt.timedelta(hours=1))) == 1


def test_edited_headline_is_stored_as_a_revision(con):
    fetch_news(con, FakeNewsClient([article()]))
    edited_at = dt.datetime(2026, 12, 16, 18, 0, tzinfo=UTC)
    edited = article(
        headline="Apple and Micron sign $8.5B memory deal", updated_at=edited_at
    )
    later = AFTER_DEC_17_CLOSE + dt.timedelta(hours=1)

    assert fetch_news(con, FakeNewsClient([edited]), now=later) == 1
    [before] = store.news_as_of(con, edited_at - dt.timedelta(minutes=1))
    [after] = store.news_as_of(con, later)
    assert before["headline"] == "Apple and Micron sign memory deal"
    assert after["headline"] == "Apple and Micron sign $8.5B memory deal"
    assert after["published_at"] == edited_at
    # Fetching the edited version again adds nothing more.
    assert fetch_news(con, FakeNewsClient([edited]), now=later) == 0


# --- prices ---


def test_bars_are_stored_by_new_york_date_with_availability(con):
    assert (
        fetch_prices(con, FakeBarsClient([daily_bar(DEC_16), daily_bar(DEC_17)])) == 2
    )

    rows = store.prices_as_of(con, AFTER_DEC_17_CLOSE)
    assert [row["date"] for row in rows] == [DEC_16, DEC_17]
    assert rows[0]["available_at"] == store.daily_bar_available_at(DEC_16)
    assert rows[0]["source"] == "alpaca:sip:raw"
    assert rows[0]["volume"] == 1_000_000


def test_price_request_uses_unadjusted_sip_daily_bars(con):
    client = FakeBarsClient([])
    fetch_prices(con, client)

    [request] = client.requests
    assert request.feed == DataFeed.SIP
    assert request.adjustment == Adjustment.RAW
    assert request.timeframe.value == "1Day"


def test_price_request_ends_before_the_last_15_minutes(con):
    client = FakeBarsClient([])
    fetch_prices(con, client)  # now is 03:00 UTC, before the end of the range

    [request] = client.requests
    # alpaca-py stores price-request times as UTC without the time zone attached.
    assert request.end.replace(tzinfo=UTC) == AFTER_DEC_17_CLOSE - dt.timedelta(
        minutes=16
    )


def test_todays_unfinished_bar_is_skipped(con):
    during_trading = dt.datetime(2026, 12, 17, 18, 0, tzinfo=UTC)  # 1 pm in New York
    bars = FakeBarsClient([daily_bar(DEC_16), daily_bar(DEC_17)])

    assert fetch_prices(con, bars, now=during_trading) == 1
    [row] = store.prices_as_of(con, during_trading)
    assert row["date"] == DEC_16


def test_prices_rerun_adds_nothing(con):
    client = FakeBarsClient([daily_bar(DEC_16)])
    fetch_prices(con, client)

    assert (
        fetch_prices(con, client, now=AFTER_DEC_17_CLOSE + dt.timedelta(hours=1)) == 0
    )


def test_changed_bar_is_a_revision_known_from_now(con):
    fetch_prices(con, FakeBarsClient([daily_bar(DEC_16, close=100.0)]))
    later = AFTER_DEC_17_CLOSE + dt.timedelta(days=1)
    changed = FakeBarsClient([daily_bar(DEC_16, close=100.5)])

    assert fetch_prices(con, changed, now=later) == 1
    [before] = store.prices_as_of(con, later - dt.timedelta(seconds=1))
    [after] = store.prices_as_of(con, later)
    assert before["close"] == 100.0
    assert after["close"] == 100.5
    assert fetch_prices(con, changed, now=later + dt.timedelta(hours=1)) == 0


# --- command line ---


def test_cli_fetches_both_and_rerun_adds_nothing(tmp_path, monkeypatch, capsys):
    news_client = FakeNewsClient([article()])
    bars_client = FakeBarsClient([daily_bar(DEC_16), daily_bar(DEC_16, symbol="MSFT")])
    keys = SimpleNamespace(
        api_key=SimpleNamespace(get_secret_value=lambda: "key"),
        secret_key=SimpleNamespace(get_secret_value=lambda: "secret"),
    )
    monkeypatch.setattr(ingest, "load_alpaca_settings", lambda: keys)
    monkeypatch.setattr(ingest, "NewsClient", lambda key, secret: news_client)
    monkeypatch.setattr(
        ingest, "StockHistoricalDataClient", lambda key, secret: bars_client
    )
    monkeypatch.setenv("AXION_DB_PATH", str(tmp_path / "cli.duckdb"))
    argv = ["--tickers", "aapl, msft", "--start", "2026-12-16", "--end", "2026-12-17"]

    ingest.main(argv)
    assert "Added 1 headlines and 2 price bars." in capsys.readouterr().out
    assert news_client.requests[0].symbols == "AAPL,MSFT"

    ingest.main(argv)
    assert "Added 0 headlines and 0 price bars." in capsys.readouterr().out


def test_cli_rejects_start_after_end():
    with pytest.raises(SystemExit):
        ingest.main(
            ["--tickers", "AAPL", "--start", "2026-12-17", "--end", "2026-12-16"]
        )


def test_ingest_never_uses_alpaca_trading():
    source = Path(ingest.__file__).read_text(encoding="utf-8")

    assert "alpaca.trading" not in source
    assert "TradingClient" not in source
    assert "alpaca.broker" not in source
