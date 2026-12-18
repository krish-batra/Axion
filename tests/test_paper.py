"""Tests for axion.paper: fills, cash and positions, with fake prices."""

import datetime as dt

import pytest
from conftest import MON, THU, TUE, WED, add_bar, close_of

from axion import paper, risk, store

UTC = dt.UTC


@pytest.fixture
def config(config_path):
    return risk.load_config(config_path).paper  # slippage 10 bps, commission $1


@pytest.fixture
def account(con):
    for day, open_, close in [(MON, 100, 101), (TUE, 102, 103), (WED, 104, 105)]:
        add_bar(con, "AAPL", day, open_, close)
    paper.open_account(con, 100_000, close_of(MON), close_of(MON))
    return con


def buy_on(con, day, quantity=10):
    return paper.place_order(
        con, "AAPL", "buy", quantity, close_of(day), "test", close_of(day)
    )


def test_order_never_fills_on_the_bar_it_was_decided_on(account, config):
    buy_on(account, MON)

    notes = paper.fill_pending(account, config, close_of(MON), close_of(MON), False)

    assert "Still pending" in notes[0]
    assert store.fills_as_of(account, close_of(WED)) == []


def test_order_waits_until_the_next_bar_is_known(account, config):
    buy_on(account, MON)
    # Tuesday at noon: Tuesday's bar isn't available until 4:30 pm.
    tuesday_noon = dt.datetime(2026, 12, 15, 17, 0, tzinfo=UTC)

    paper.fill_pending(account, config, tuesday_noon, tuesday_noon, False)

    assert store.orders_as_of(account, tuesday_noon)[0]["status"] == "pending"


def test_order_fills_at_next_open_with_slippage(account, config):
    buy_on(account, MON)

    paper.fill_pending(account, config, close_of(TUE), close_of(TUE), False)

    [fill] = store.fills_as_of(account, close_of(TUE))
    assert fill["price"] == pytest.approx(102 * 1.001)  # Tuesday's open, 10 bps worse
    tuesday_open = dt.datetime(2026, 12, 15, 14, 30, tzinfo=UTC)  # 9:30 New York
    assert fill["filled_at"] == tuesday_open
    assert store.orders_as_of(account, close_of(TUE))[0]["status"] == "filled"


def test_sell_slippage_lowers_the_price(account, config):
    buy_on(account, MON)
    paper.fill_pending(account, config, close_of(TUE), close_of(TUE), False)
    paper.place_order(account, "AAPL", "sell", 10, close_of(TUE), "test", close_of(TUE))

    paper.fill_pending(account, config, close_of(WED), close_of(WED), False)

    sell = store.fills_as_of(account, close_of(WED))[1]
    assert sell["price"] == pytest.approx(104 * 0.999)


def test_cash_positions_and_equity_add_up(account, config):
    buy_on(account, MON)
    paper.fill_pending(account, config, close_of(TUE), close_of(TUE), False)

    cost = 10 * 102 * 1.001 + 1  # shares, open with slippage, commission
    assert paper.cash(account, close_of(TUE)) == pytest.approx(100_000 - cost)
    assert paper.positions(account, close_of(TUE)) == {"AAPL": 10}
    # Valued at Tuesday's close of 103.
    assert paper.equity(account, close_of(TUE)) == pytest.approx(100_000 - cost + 1030)
    # Before the fill, nothing had changed.
    assert paper.positions(account, close_of(MON)) == {}


def test_halt_cancels_pending_orders_and_logs_it(account, config):
    buy_on(account, MON)

    notes = paper.fill_pending(
        account, config, close_of(TUE), close_of(TUE), halted=True
    )

    assert "halted" in notes[0]
    assert store.orders_as_of(account, close_of(TUE))[0]["status"] == "cancelled"
    assert store.fills_as_of(account, close_of(THU)) == []
    [event] = store.risk_events_as_of(account, close_of(TUE))
    assert event["kind"] == "cancelled"


def test_buy_without_enough_cash_at_fill_is_cancelled(account, config):
    buy_on(account, MON, quantity=1_000)  # $102,000 at Tuesday's open

    paper.fill_pending(account, config, close_of(TUE), close_of(TUE), False)

    order = store.orders_as_of(account, close_of(TUE))[0]
    assert order["status"] == "cancelled"
    assert "cash" in order["status_reason"]


def test_orders_and_fills_are_kept_after_filling(account, config):
    buy_on(account, MON)
    paper.fill_pending(account, config, close_of(TUE), close_of(TUE), False)

    # The pending status is still visible for a time before the fill.
    assert store.orders_as_of(account, close_of(MON))[0]["status"] == "pending"
