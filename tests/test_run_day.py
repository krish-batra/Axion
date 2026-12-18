"""Tests for axion.run_day: a whole day, end to end, on fake data."""

import datetime as dt
import re
from pathlib import Path

import pytest
from conftest import COMMIT, DIGEST, MON, THU, TUE, WED, add_bar, add_fact, close_of

from axion import run_day, store

MONDAY_MORNING = dt.datetime(2026, 12, 14, 13, 0, tzinfo=dt.UTC)
LATER = dt.datetime(2026, 12, 31, tzinfo=dt.UTC)  # the real clock: after every test day


@pytest.fixture
def market(con):
    for day, aapl, nvda in [
        (MON, 200, 100),
        (TUE, 202, 101),
        (WED, 204, 102),
        (THU, 206, 103),
    ]:
        add_bar(con, "AAPL", day, aapl, aapl + 1)
        add_bar(con, "NVDA", day, nvda, nvda + 1)
    return con


def run(con, day, config_path):
    return run_day.run_day(con, day, LATER, DIGEST, COMMIT, config_path)


def test_signal_becomes_an_order_that_fills_next_day(market, config_path):
    add_fact(market, "Apple beats estimates", MONDAY_MORNING, ["Apple"])

    monday = run(market, MON, config_path)
    assert monday.signals == ["buy AAPL: Apple beats estimates"]
    # 5% of $100,000 at Monday's close of $201 is 24 shares.
    assert monday.placed == ["buy 24 AAPL (fills at the next open)"]
    assert monday.positions == {}

    tuesday = run(market, TUE, config_path)
    assert tuesday.fills == ["Filled buy 24 AAPL at $202.20 on 2026-12-15"]
    assert tuesday.positions == {"AAPL": 24}
    assert tuesday.signals == []  # Monday's news isn't acted on twice


def test_kill_switch_blocks_every_order(market, config_path, halt_path):
    add_fact(market, "Apple beats estimates", MONDAY_MORNING, ["Apple"])
    halt_path.write_text("{}")

    report = run(market, MON, config_path)

    assert report.halted
    assert report.placed == []
    assert report.blocked == ["buy 24 AAPL: Trading is halted by the kill switch"]
    [event] = store.risk_events_as_of(market, LATER)
    assert (event["kind"], event["check_name"]) == ("rejected", "halt")


def test_kill_switch_cancels_orders_placed_before_it(market, config_path, halt_path):
    add_fact(market, "Apple beats estimates", MONDAY_MORNING, ["Apple"])
    run(market, MON, config_path)
    halt_path.write_text("{}")

    tuesday = run(market, TUE, config_path)

    assert tuesday.fills == ["Cancelled buy 24 AAPL: trading is halted"]
    assert tuesday.positions == {}


def test_ticker_off_the_allowlist_is_rejected_and_logged(market, config_path):
    add_bar(market, "TSLA", MON, 400, 401)
    add_fact(market, "Tesla beats estimates", MONDAY_MORNING, ["Tesla"])

    report = run(market, MON, config_path)

    assert report.placed == []
    assert report.blocked == ["buy 12 TSLA: TSLA is not on the allowlist"]
    [event] = store.risk_events_as_of(market, LATER)
    assert (event["kind"], event["check_name"], event["ticker"]) == (
        "rejected",
        "allowlist",
        "TSLA",
    )


def test_position_limit_breach_is_rejected_and_logged(market, config_path):
    config_path.write_text(
        config_path.read_text().replace("order_size_pct = 5", "order_size_pct = 20"),
        encoding="utf-8",
    )
    add_fact(market, "Apple beats estimates", MONDAY_MORNING, ["Apple"])

    report = run(market, MON, config_path)

    assert report.placed == []
    assert "over the 10% limit" in report.blocked[0]
    [event] = store.risk_events_as_of(market, LATER)
    assert event["check_name"] == "position_size"
    assert event["ticker"] == "AAPL"


def test_sell_signal_without_a_position_is_avoided(market, config_path):
    add_fact(market, "Nvidia misses estimates", MONDAY_MORNING, ["Nvidia"], "negative")

    report = run(market, MON, config_path)

    assert report.placed == []
    assert "Avoid NVDA: nothing held to sell" in report.notes


def test_sell_signal_sells_the_whole_position(market, config_path):
    add_fact(market, "Apple beats estimates", MONDAY_MORNING, ["Apple"])
    run(market, MON, config_path)
    run(market, TUE, config_path)  # the buy fills
    add_fact(
        market,
        "Apple cuts outlook",
        close_of(TUE) + dt.timedelta(hours=12),
        ["Apple"],
        "negative",
    )

    wednesday = run(market, WED, config_path)
    assert wednesday.placed == ["sell 24 AAPL (fills at the next open)"]
    thursday = run(market, THU, config_path)
    assert thursday.positions == {}


def test_same_date_twice_or_backwards_is_refused(market, config_path):
    run(market, TUE, config_path)

    with pytest.raises(SystemExit, match="dates must move forward"):
        run(market, TUE, config_path)
    with pytest.raises(SystemExit, match="dates must move forward"):
        run(market, MON, config_path)


def test_a_day_that_has_not_closed_yet_is_refused(market, config_path):
    monday_noon = dt.datetime(2026, 12, 14, 17, 0, tzinfo=dt.UTC)

    with pytest.raises(SystemExit, match="can't be run until"):
        run_day.run_day(market, MON, monday_noon, DIGEST, COMMIT, config_path)


def test_a_day_without_prices_is_refused(market, config_path):
    saturday = dt.date(2026, 12, 19)

    with pytest.raises(SystemExit, match="not a trading day"):
        run(market, saturday, config_path)


def test_broken_config_rejects_orders(market, config_path):
    run(market, MON, config_path)  # opens the account with a good config
    add_fact(
        market,
        "Apple beats estimates",
        close_of(MON) + dt.timedelta(hours=1),
        ["Apple"],
    )
    config_path.write_text("broken = [", encoding="utf-8")

    report = run(market, TUE, config_path)

    assert report.placed == []
    assert "could not be loaded" in report.blocked[0]


def test_report_prints(market, config_path, capsys):
    report = run(market, MON, config_path)
    run_day.print_report(report)

    output = capsys.readouterr().out
    assert "=== 2026-12-14" in output
    assert "Equity $100,000.00" in output


def test_no_alpaca_trading_code_anywhere():
    # Rule 1: no code that could place real orders, in any file of the package.
    for path in Path(run_day.__file__).parent.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"alpaca\.(trading|broker)|TradingClient", source), path
