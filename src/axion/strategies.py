"""Backtest strategies: small, explainable rules that pick target positions.

A strategy sees only a Market (prices known at the decision time) and a
Context (the day and what is held). Each trading day after the close it
returns target weights, as fractions of equity ({"SPY": 1.0} means "all in
SPY", {} means "all cash"), or None to change nothing.

Prices are split- and dividend-adjusted, so strategies may use them only as
ratios (returns, or a price compared with its own average), never as levels.

The parameters (200 days, 12 months, top 20) are the usual textbook values,
not tuned. Any tuning must use walk-forward testing (see CLAUDE.md).
"""

import datetime as dt
from dataclasses import dataclass
from statistics import fmean

BENCHMARK = "SPY"


@dataclass
class Context:
    day: dt.date
    previous_day: dt.date | None  # the trading day before, or None on the first
    held: dict[str, int]  # ticker -> shares held now


class BuyAndHoldSPY:
    """The benchmark: put everything in SPY on the first day and keep it."""

    name = "buy_and_hold_spy"
    survivorship_biased = False

    def targets(self, market, context: Context) -> dict[str, float] | None:
        if BENCHMARK in context.held:
            return None
        return {BENCHMARK: 1.0}


class Trend:
    """Hold SPY while its close is above its 200-day average; otherwise cash."""

    name = "trend"
    survivorship_biased = False
    days = 200

    def targets(self, market, context: Context) -> dict[str, float] | None:
        closes = market.closes([BENCHMARK], self.days).get(BENCHMARK)
        if closes is None:
            return None  # not enough history yet
        above = closes[-1] > fmean(closes)
        holding = BENCHMARK in context.held
        if above and not holding:
            return {BENCHMARK: 1.0}
        if not above and holding:
            return {}
        return None


class Momentum:
    """Once a month, hold the 20 stocks that rose most over the past 12 months.

    Equal weights (5% each). By default it picks from the S&P 500 members on
    each date. Given a fixed list instead (today's members), its results are
    survivorship-biased. Either way, tickers with a flagged bar (see
    quality.py) inside the 12-month window are skipped.
    """

    lookback_days = 252  # trading days in a year
    top = 20

    def __init__(self, universe: list[str] | None = None, name: str = "momentum"):
        self.universe = universe
        self.name = name
        self.survivorship_biased = universe is not None

    def targets(self, market, context: Context) -> dict[str, float] | None:
        previous = context.previous_day
        if previous is not None and previous.month == context.day.month:
            return None  # rebalance only on the first trading day of a month
        count = self.lookback_days + 1  # one more close, for a full 252-day return
        if self.universe is not None:
            tickers = self.universe
        else:
            tickers = [t for t in market.members() if t != BENCHMARK]
        flagged = market.flagged(tickers, count)
        closes = market.closes([t for t in tickers if t not in flagged], count)
        if len(closes) < self.top:
            return None  # not enough stocks with a year of clean history yet
        returns = {
            ticker: series[-1] / series[0] - 1 for ticker, series in closes.items()
        }
        # Highest return first; ties broken by ticker so the result is repeatable.
        ranked = sorted(returns, key=lambda ticker: (-returns[ticker], ticker))
        return {ticker: 1 / self.top for ticker in ranked[: self.top]}
