"""Tests for axion.signal, the placeholder rule."""

import datetime as dt

from conftest import COMMIT, DIGEST, MON, TUE, add_fact, close_of

from axion.signal import signals

MONDAY_MORNING = dt.datetime(2026, 12, 14, 13, 0, tzinfo=dt.UTC)


def run(con, since=None, t=None):
    return signals(con, since, t or close_of(MON), DIGEST, COMMIT)


def test_positive_and_negative_earnings_give_buy_and_sell(con):
    add_fact(con, "Apple beats estimates", MONDAY_MORNING, ["Apple"], "positive")
    add_fact(con, "Nvidia misses estimates", MONDAY_MORNING, ["Nvidia"], "negative")

    found, _ = run(con)

    assert [(s.ticker, s.action) for s in found] == [("AAPL", "buy"), ("NVDA", "sell")]


def test_rumors_are_ignored(con):
    add_fact(
        con, "Apple said to beat estimates", MONDAY_MORNING, ["Apple"], is_fact=False
    )

    found, notes = run(con)

    assert found == []
    assert "rumor" in notes[0]


def test_other_events_and_neutral_tone_give_nothing(con):
    add_fact(
        con,
        "Apple buys startup",
        MONDAY_MORNING,
        ["Apple"],
        event_type="corporate_action",
    )
    add_fact(con, "Apple reports results", MONDAY_MORNING, ["Apple"], tone="neutral")

    assert run(con) == ([], [])


def test_facts_not_yet_known_are_invisible(con):
    after_close = close_of(MON) + dt.timedelta(minutes=1)
    add_fact(con, "Apple beats estimates", after_close, ["Apple"])
    # Published in time, but extracted after the decision time.
    add_fact(con, "Nvidia beats", MONDAY_MORNING, ["Nvidia"], extracted_at=after_close)

    assert run(con) == ([], [])
    found, _ = run(con, t=close_of(TUE))
    assert {s.ticker for s in found} == {"AAPL", "NVDA"}


def test_facts_used_by_an_earlier_run_are_skipped(con):
    add_fact(con, "Apple beats estimates", MONDAY_MORNING, ["Apple"])

    found, _ = run(con, since=close_of(MON), t=close_of(TUE))

    assert found == []


def test_conflicting_signals_for_a_ticker_are_skipped(con):
    add_fact(con, "Apple beats on iPhone", MONDAY_MORNING, ["Apple"], "positive")
    add_fact(con, "Apple misses on Mac", MONDAY_MORNING, ["Apple"], "negative")

    found, notes = run(con)

    assert found == []
    assert "buy and sell" in notes[0]


def test_unknown_company_is_noted(con):
    add_fact(con, "Acme beats estimates", MONDAY_MORNING, ["Acme"])

    found, notes = run(con)

    assert found == []
    assert "No ticker for 'Acme'" in notes[0]
