"""Tests for axion.strategies, with a fake market that returns fixed closes."""

import datetime as dt

from axion.strategies import BuyAndHoldSPY, Context, Momentum, Trend


class FakeMarket:
    def __init__(self, closes: dict[str, list[float]]):
        self.data = closes

    def closes(self, tickers, count):
        return {
            ticker: series[-count:]
            for ticker, series in self.data.items()
            if ticker in tickers and len(series) >= count
        }


JAN_30, FEB_2, FEB_3 = dt.date(2026, 1, 30), dt.date(2026, 2, 2), dt.date(2026, 2, 3)


def context(held=None, day=FEB_3, previous=FEB_2):
    return Context(day=day, previous_day=previous, held=held or {})


def test_buy_and_hold_buys_spy_once():
    strategy = BuyAndHoldSPY()
    assert strategy.targets(FakeMarket({}), context()) == {"SPY": 1.0}
    assert strategy.targets(FakeMarket({}), context({"SPY": 10})) is None


def test_trend_waits_for_200_closes():
    assert Trend().targets(FakeMarket({"SPY": [1.0] * 199}), context()) is None


def test_trend_buys_above_its_average_and_sells_below():
    rising = FakeMarket({"SPY": [100.0] * 199 + [110.0]})
    falling = FakeMarket({"SPY": [100.0] * 199 + [90.0]})

    assert Trend().targets(rising, context()) == {"SPY": 1.0}
    assert Trend().targets(rising, context({"SPY": 5})) is None  # already in
    assert Trend().targets(falling, context({"SPY": 5})) == {}  # to cash
    assert Trend().targets(falling, context()) is None  # already out


def test_trend_uses_only_the_last_200_closes():
    # A huge old price outside the 200-day window must not count.
    market = FakeMarket({"SPY": [10_000.0] + [100.0] * 199 + [101.0]})
    assert Trend().targets(market, context()) == {"SPY": 1.0}


def series(total_return: float) -> list[float]:
    """253 closes rising (or falling) by total_return overall."""
    return [100.0] * 252 + [100.0 * (1 + total_return)]


def test_momentum_picks_the_top_20_by_12_month_return_with_equal_weights():
    closes = {f"S{n:02}": series(n / 100) for n in range(30)}  # S29 rose most
    strategy = Momentum(list(closes))

    targets = strategy.targets(FakeMarket(closes), context(day=FEB_2, previous=JAN_30))

    assert set(targets) == {f"S{n:02}" for n in range(10, 30)}
    assert all(weight == 0.05 for weight in targets.values())


def test_momentum_rebalances_only_when_the_month_changes():
    closes = {f"S{n:02}": series(n / 100) for n in range(30)}
    strategy = Momentum(list(closes))

    assert (
        strategy.targets(FakeMarket(closes), context(day=FEB_3, previous=FEB_2)) is None
    )
    first_day = context(day=FEB_2, previous=None)
    assert strategy.targets(FakeMarket(closes), first_day) is not None


def test_momentum_breaks_ties_by_ticker_and_skips_short_histories():
    closes = {f"S{n:02}": series(0.1) for n in range(25)}
    closes["NEW"] = [100.0, 500.0]  # listed recently: no 12-month return yet
    strategy = Momentum(list(closes))

    targets = strategy.targets(FakeMarket(closes), context(day=FEB_2, previous=JAN_30))

    assert sorted(targets) == [f"S{n:02}" for n in range(20)]


def test_momentum_waits_until_20_stocks_have_a_year_of_history():
    closes = {f"S{n:02}": series(0.1) for n in range(19)}
    strategy = Momentum(list(closes))
    assert (
        strategy.targets(FakeMarket(closes), context(day=FEB_2, previous=JAN_30))
        is None
    )


def test_only_momentum_is_marked_survivorship_biased():
    assert Momentum([]).survivorship_biased
    assert not BuyAndHoldSPY().survivorship_biased
    assert not Trend().survivorship_biased
