"""Replay strategies over past days, in separate simulated accounts.

Each day, after the close:
1. fill orders decided the day before, at today's open (paper.fill_pending),
2. value the account at today's close,
3. ask the strategy for target weights, seeing only prices known by now,
4. turn the targets into orders, each checked by risk.check.

Each strategy gets its own database file in data/backtests/, holding a copy of
the adjusted price snapshot, so a backtest can never touch the paper account.
The live kill switch doesn't apply to these simulated accounts.

Run: uv run python -m axion.backtest
"""

import argparse
import bisect
import datetime as dt
import itertools
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean, stdev

from axion import paper, risk, store, universe
from axion.backfill import SNAPSHOT_PREFIX
from axion.settings import REPO
from axion.strategies import BENCHMARK, BuyAndHoldSPY, Context, Momentum, Trend

RESULTS_DIR = REPO / "backtests" / "runs"
ACCOUNTS_DIR = REPO / "data" / "backtests"
DEFAULT_START = dt.date(2017, 1, 3)  # 2016 is kept as warm-up for the averages
TRADING_DAYS_PER_YEAR = 252
# A held stock with no trading for this many days in a row is treated as gone
# (acquired, renamed or delisted) and sold at its last close.
GONE_AFTER_DAYS = 5
# Buys use 99% of equity, leaving room for slippage and the gap between the
# close we size at and the next open we fill at.
CASH_BUFFER = 0.99


class Market:
    """The prices a strategy may see: only bars available by time t."""

    def __init__(self, con, t: dt.datetime, source: str):
        self.con, self.t, self.source = con, t, source
        self.latest_seen: dt.datetime | None = None  # for tests

    def closes(self, tickers: list[str], count: int) -> dict[str, list[float]]:
        """The last `count` closes per ticker, oldest first.

        Tickers with fewer than `count` closes known by t are left out.
        """
        # Calendar days to cover `count` trading days, with room for holidays.
        start = (self.t - dt.timedelta(days=int(count * 1.5) + 10)).date()
        bars = store.prices_as_of(self.con, self.t, tickers, self.source, start)
        series: dict[str, list[float]] = {}
        for bar in bars:  # sorted by ticker, then date
            if bar["available_at"] > self.t:  # never happens; a second guard
                raise RuntimeError(f"Look-ahead: {bar['ticker']} {bar['date']}")
            if self.latest_seen is None or bar["available_at"] > self.latest_seen:
                self.latest_seen = bar["available_at"]
            series.setdefault(bar["ticker"], []).append(bar["close"])
        return {
            ticker: values[-count:]
            for ticker, values in series.items()
            if len(values) >= count
        }

    def members(self) -> list[str]:
        """The index members on this day."""
        return store.members_as_of(self.con, self.t)

    def flagged(self, tickers: list[str], count: int) -> set[str]:
        """Tickers with a flagged bar among (at least) their last `count` bars."""
        start = (self.t - dt.timedelta(days=int(count * 1.5) + 10)).date()
        flags = store.flags_as_of(self.con, self.t, self.source, tickers, start)
        return {flag["ticker"] for flag in flags}


@dataclass
class Result:
    strategy: str
    survivorship_biased: bool
    equity: list[tuple[dt.date, float]] = field(default_factory=list)
    decisions: list[tuple[dt.date, dict[str, float]]] = field(default_factory=list)
    trades: int = 0
    commission: float = 0.0
    slippage: float = 0.0
    rejected: int = 0
    cancelled: int = 0
    removals: list[dict] = field(default_factory=list)
    bad_prices: list[dict] = field(default_factory=list)


def trading_days(con, source: str, start: dt.date, end: dt.date, now) -> list[dt.date]:
    """Days SPY traded between start and end: the backtest's calendar.

    Which days the market is open is known in advance, so reading the whole
    calendar up front isn't look-ahead. No prices are taken from this read.
    """
    bars = store.prices_as_of(con, now, [BENCHMARK], source, start)
    return [bar["date"] for bar in bars if bar["date"] <= end]


def rebalance(con, targets, t, account: risk.Account, closes, config, name, now):
    """Turn target weights into orders. Return how many were rejected."""
    held = account.positions
    wanted = {
        ticker: math.floor(weight * account.equity * CASH_BUFFER / closes[ticker])
        for ticker, weight in targets.items()
    }
    sells = {
        ticker: shares - wanted.get(ticker, 0)
        for ticker, shares in held.items()
        if shares > wanted.get(ticker, 0)
    }
    buys = {
        ticker: shares - held.get(ticker, 0)
        for ticker, shares in sorted(wanted.items())
        if shares > held.get(ticker, 0)
    }
    # Track what the account will look like once the sells go through.
    cash = account.cash
    positions = dict(held)
    rejected = 0
    orders = [("sell", ticker, quantity) for ticker, quantity in sorted(sells.items())]
    orders += [("buy", ticker, quantity) for ticker, quantity in buys.items()]
    for side, ticker, quantity in orders:
        projected = risk.Account(cash, account.equity, positions, None)
        rejection = risk.check(
            ticker, side, quantity, closes[ticker], projected, config, halted=False
        )
        if rejection is not None:
            store.insert_risk_event(
                con,
                t,
                "rejected",
                rejection.reason,
                now,
                check_name=rejection.check_name,
                ticker=ticker,
                side=side,
                quantity=quantity,
            )
            rejected += 1
            continue
        paper.place_order(con, ticker, side, quantity, t, name, now)
        change = quantity if side == "buy" else -quantity
        positions[ticker] = positions.get(ticker, 0) + change
        if positions[ticker] == 0:
            del positions[ticker]
        cash += (
            -quantity * closes[ticker] if side == "buy" else quantity * closes[ticker]
        )
    return rejected


def failed_companies(con, t: dt.datetime) -> dict[str, dict]:
    """Tickers removed from the index by t because the company failed."""
    return {
        change["removed_ticker"]: change
        for change in store.index_changes_as_of(con, t)
        if change["removed_ticker"]
        and universe.FAILURE_PATTERN.search(change["reason"] or "")
    }


def missed_days(days: list[dt.date], position: int, last: dt.date) -> int:
    """How many trading days, up to days[position], came after `last`."""
    return position + 1 - bisect.bisect_right(days, last)


def settle_removed(con, held, day, days, t, source, now) -> tuple[list, list]:
    """Close positions in stocks that failed or stopped trading. Return what happened.

    A company removed from the index as a failure (bankruptcy, receivership) is
    written off at $0 on the removal date. A stock with no trading for
    GONE_AFTER_DAYS days is sold at its last close.
    """
    if not held:
        return [], []
    removals, bad_prices = [], []
    failures = failed_companies(con, t)
    start = (t - dt.timedelta(days=45)).date()
    last_active: dict[str, dict] = {}
    for bar in store.prices_as_of(con, t, list(held), source, start):
        if bar["date"] == day and bar["close"] <= 0:
            bad_prices.append(
                {"ticker": bar["ticker"], "date": day, "close": bar["close"]}
            )
        if bar["volume"] > 0 and bar["close"] > 0:
            last_active[bar["ticker"]] = bar
    position = days.index(day)
    for ticker, quantity in sorted(held.items()):
        last = last_active.get(ticker)
        failure = failures.get(ticker)
        if failure is not None and (day - failure["effective_date"]).days <= 30:
            price, kind, reason = 0.0, "failure_written_off", failure["reason"]
        elif last is None or missed_days(days, position, last["date"]) >= (
            GONE_AFTER_DAYS
        ):
            price = last["close"] if last else 0.0
            kind, reason = (
                "stopped_trading_sold",
                "No trading since " + (str(last["date"]) if last else "45+ days ago"),
            )
        else:
            continue
        paper.close_position(con, ticker, quantity, price, t, f"removed: {reason}", now)
        removals.append(
            {
                "ticker": ticker,
                "date": day.isoformat(),
                "kind": kind,
                "quantity": quantity,
                "price": price,
                "last_close": last["close"] if last else None,
                "last_trading_day": last["date"].isoformat() if last else None,
                "value_at_last_close": round(quantity * last["close"], 2)
                if last
                else None,
                "reason": reason,
            }
        )
    return removals, bad_prices


def run(strategy, con, config: risk.BacktestConfig, allowlist, source, days, now):
    """Replay the strategy over the given trading days in the account `con`."""
    checks = config.as_config(allowlist)
    result = Result(strategy.name, strategy.survivorship_biased)
    paper.open_account(
        con, config.paper.starting_cash, store.daily_bar_available_at(days[0]), now
    )
    previous = None
    for day in days:
        t = store.daily_bar_available_at(day)
        for note in paper.fill_pending(con, config.paper, t, now, False, source):
            if note.startswith("Cancelled"):
                result.cancelled += 1
        removals, bad_prices = settle_removed(
            con, paper.positions(con, t), day, days, t, source, now
        )
        result.removals += removals
        result.bad_prices += bad_prices
        held = paper.positions(con, t)
        equity = paper.equity(con, t, source)
        result.equity.append((day, equity))

        context = Context(day=day, previous_day=previous, held=held)
        targets = strategy.targets(Market(con, t, source), context)
        previous = day
        if targets is None or day == days[-1]:
            continue  # nothing to do, or no next open left to fill at
        result.decisions.append((day, targets))
        tickers = sorted(set(targets) | set(held))
        closes = paper.latest_closes(con, t, tickers, source)
        account = risk.Account(paper.cash(con, t), equity, held, None)
        result.rejected += rebalance(
            con, targets, t, account, closes, checks, strategy.name, now
        )

    end = store.daily_bar_available_at(days[-1])
    slippage = config.paper.slippage_bps / 10_000
    closed_out = {
        order["id"]
        for order in store.orders_as_of(con, end)
        if order["reason"].startswith("removed:")
    }
    for fill in store.fills_as_of(con, end):
        if fill["order_id"] in closed_out:
            continue  # not a market trade: no slippage, counted under removals
        result.trades += 1
        result.commission += fill["commission"]
        factor = 1 + slippage if fill["side"] == "buy" else 1 - slippage
        result.slippage += (
            abs(fill["price"] - fill["price"] / factor) * fill["quantity"]
        )
    return result


# --- metrics ---


def daily_returns(equity: list[tuple[dt.date, float]]) -> list[float]:
    return [
        after / before - 1 for (_, before), (_, after) in itertools.pairwise(equity)
    ]


def max_drawdown(equity: list[tuple[dt.date, float]]) -> float:
    """The biggest fall from a peak to a later low, as a negative fraction."""
    peak, worst = equity[0][1], 0.0
    for _, value in equity:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst


def sharpe(returns: list[float]) -> float | None:
    """Average daily return over its variability, scaled to a year.

    Uses a 0% risk-free rate: the return of cash is taken as zero.
    """
    if len(returns) < 2 or stdev(returns) == 0:
        return None
    return fmean(returns) / stdev(returns) * math.sqrt(TRADING_DAYS_PER_YEAR)


def yearly_returns(equity: list[tuple[dt.date, float]]) -> dict[int, float]:
    """Return per calendar year, from the last value of the year before."""
    years: dict[int, float] = {}
    start_value = equity[0][1]
    for day, value in equity:
        years[day.year] = value  # ends up as the year's last value
    result, before = {}, start_value
    for year, value in years.items():
        result[year] = value / before - 1
        before = value
    return result


def metrics(result: Result) -> dict:
    values = result.equity
    total = values[-1][1] / values[0][1] - 1
    returns = daily_returns(values)
    years = len(returns) / TRADING_DAYS_PER_YEAR
    return {
        "strategy": result.strategy,
        "survivorship_biased": result.survivorship_biased,
        "start_equity": round(values[0][1], 2),
        "end_equity": round(values[-1][1], 2),
        "total_return": total,
        "annualized_return": (1 + total) ** (1 / years) - 1 if years else None,
        "yearly_returns": {str(y): r for y, r in yearly_returns(values).items()},
        "max_drawdown": max_drawdown(values),
        "sharpe": sharpe(returns),
        "trades": result.trades,
        "commission": round(result.commission, 2),
        "slippage": round(result.slippage, 2),
        "costs": round(result.commission + result.slippage, 2),
        "orders_rejected": result.rejected,
        "orders_cancelled": result.cancelled,
        "removals": result.removals,
        "bad_prices_valued_at_last_good_close": result.bad_prices,
    }


def spy_return(con, source, start: dt.date, end: dt.date, now) -> float:
    """SPY's actual adjusted close-to-close return from start to end."""
    bars = store.prices_as_of(con, now, [BENCHMARK], source, start)
    closes = [bar["close"] for bar in bars if bar["date"] <= end]
    return closes[-1] / closes[0] - 1


# --- report ---

SURVIVORSHIP_NOTE = "SURVIVORSHIP-BIASED: universe = S&P 500 members as of {as_of}"
POINT_IN_TIME_NOTE = (
    "Picks from the S&P 500 members on each date ({sources}). Remaining biases: "
    "the member list is unofficial; a renamed ticker is sold and may be bought "
    "back under its new name; a stock that stops trading is sold at its last "
    "close, which is generous for halts; only failures Wikipedia names are "
    "written off at $0."
)


def print_report(report: dict) -> None:
    def pct(value):
        return "n/a" if value is None else f"{value * 100:+.1f}%"

    print(f"Backtest {report['start']} to {report['end']}, prices {report['source']}")
    print(
        f"SPY actual adjusted return: {pct(report['spy_actual_return'])} "
        f"(buy-and-hold differs by {pct(report['benchmark_tracking_difference'])})"
    )
    print("Sharpe ratios use a 0% risk-free rate.\n")
    rows = report["strategies"]
    names = [row["strategy"] for row in rows]
    lines = [
        ("Total return", [pct(row["total_return"]) for row in rows]),
        ("Annualized", [pct(row["annualized_return"]) for row in rows]),
        ("Max drawdown", [pct(row["max_drawdown"]) for row in rows]),
        (
            "Sharpe",
            [
                "n/a" if row["sharpe"] is None else f"{row['sharpe']:.2f}"
                for row in rows
            ],
        ),
        ("Trades", [str(row["trades"]) for row in rows]),
        ("Costs", [f"${row['costs']:,.0f}" for row in rows]),
        ("End equity", [f"${row['end_equity']:,.0f}" for row in rows]),
    ]
    years = list(rows[0]["yearly_returns"])
    lines += [
        (year, [pct(row["yearly_returns"].get(year)) for row in rows]) for year in years
    ]
    width = max(len(name) for name in names) + 2
    print(f"{'':14}" + "".join(f"{name:>{width}}" for name in names))
    for label, cells in lines:
        print(f"{label:14}" + "".join(f"{cell:>{width}}" for cell in cells))
    print()
    for row in rows:
        if row["survivorship_biased"]:
            print(row["strategy"] + ": " + report["survivorship_note"])
        elif row["strategy"].startswith("momentum"):
            print(row["strategy"] + ": " + report["point_in_time_note"])
    print(
        "\nFailures in the period (removed from the index, written off at $0 if held):"
    )
    for case in report["failures_in_period"]:
        held_by = [
            row["strategy"]
            for row in rows
            if any(
                r["ticker"] == case["ticker"] and r["kind"] == "failure_written_off"
                for r in row["removals"]
            )
        ]
        print(
            f"  {case['date']} {case['ticker']}: {case['reason']} "
            f"Held by: {', '.join(held_by) or 'none'}"
        )
    for row in rows:
        if not row["removals"] and not row["bad_prices_valued_at_last_good_close"]:
            continue
        print(
            f"\n{row['strategy']}: positions closed because the stock left the market"
        )
        for r in row["removals"]:
            lost = r["value_at_last_close"] or 0
            print(
                f"  {r['date']} {r['ticker']} x{r['quantity']}: {r['kind']} at "
                f"${r['price']:.2f} (last close ${r['last_close'] or 0:.2f}, "
                f"worth ${lost:,.0f} then)"
            )
        for b in row["bad_prices_valued_at_last_good_close"]:
            print(
                f"  {b['date']} {b['ticker']}: bad close {b['close']:.2f}, valued at last good close"
            )


def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def save_report(report: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{report['timestamp']}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def latest_snapshot(con, now) -> str:
    sources = {
        row["source"]
        for row in store.backfill_progress_as_of(con, now)
        if row["source"].startswith(SNAPSHOT_PREFIX)
    }
    if not sources:
        raise SystemExit(
            "No adjusted snapshot yet: run uv run python -m axion.backfill"
        )
    return max(sources)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backtest the strategies.")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=None)
    args = parser.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")

    config = risk.load_config()
    if config.backtest is None:
        raise SystemExit("config/axion.toml has no [backtest] section")
    live_path = store.Settings().db_path
    live = store.connect(live_path)
    try:
        source = latest_snapshot(live, now)
        members = store.universe_as_of(live, now)
        past_members = store.member_tickers_between(live, now, args.start)
        membership_sources = store.membership_sources(live, now)
        failures = failed_companies(live, now)
    finally:
        live.close()
    if not past_members:
        raise SystemExit("No past members stored: run uv run python -m axion.universe")
    stocks = [row["ticker"] for row in members if row["ticker"] != BENCHMARK]
    allowlist = sorted(set(stocks) | set(past_members) | {BENCHMARK})
    universe_as_of = members[0]["as_of"].date().isoformat()

    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    days = None
    strategies = [
        BuyAndHoldSPY(),
        Trend(),
        Momentum(),  # members on each date
        # Today's list, kept to show how much survivorship bias adds.
        Momentum(stocks, name="momentum_current_list"),
    ]
    for strategy in strategies:
        path = ACCOUNTS_DIR / f"{stamp}-{strategy.name}.duckdb"
        con = store.connect(path)
        try:
            store.copy_backtest_data(con, live_path, source)
            if days is None:
                end = args.end or now.astimezone(store.MARKET_TIMEZONE).date()
                days = trading_days(con, source, args.start, end, now)
                spy_actual = spy_return(con, source, days[0], days[-1], now)
            print(f"Running {strategy.name} over {len(days)} days...")
            result = run(strategy, con, config.backtest, allowlist, source, days, now)
        finally:
            con.close()
        reports.append(metrics(result))

    report = {
        "timestamp": stamp,
        "git_commit": run_git("rev-parse", "HEAD"),
        "uncommitted_changes": run_git(
            "status", "--porcelain", "--", ".", ":(exclude)backtests/runs"
        )
        != "",
        "source": source,
        "universe_source": universe.SOURCE_URL,
        "universe_as_of": universe_as_of,
        "survivorship_note": SURVIVORSHIP_NOTE.format(as_of=universe_as_of),
        "membership_sources": membership_sources,
        "point_in_time_note": POINT_IN_TIME_NOTE.format(
            sources=", ".join(membership_sources)
        ),
        "failures_in_period": [
            {
                "date": change["effective_date"].isoformat(),
                "ticker": ticker,
                "reason": change["reason"],
            }
            for ticker, change in sorted(
                failures.items(), key=lambda item: item[1]["effective_date"]
            )
            if days[0] <= change["effective_date"] <= days[-1]
        ],
        "start": days[0].isoformat(),
        "end": days[-1].isoformat(),
        "trading_days": len(days),
        "sharpe_risk_free": 0,
        "config": config.backtest.model_dump(),
        "spy_actual_return": spy_actual,
        "benchmark_tracking_difference": reports[0]["total_return"] - spy_actual,
        "strategies": reports,
    }
    print()
    print_report(report)
    print(f"\nSaved {save_report(report).relative_to(REPO)}")


if __name__ == "__main__":
    main()
