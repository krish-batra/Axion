"""Tests for axion.backtest, on small fake price series. No internet needed."""

import datetime as dt
import math

import pytest
from conftest import close_of

from axion import backtest, paper, risk, store
from axion.strategies import BuyAndHoldSPY, Momentum, Trend

SOURCE = "fake:adjusted"
UTC = dt.UTC
NOW = dt.datetime(2030, 1, 1, tzinfo=UTC)  # real time: after every fake day


def weekdays(count: int, start=dt.date(2025, 1, 6)) -> list[dt.date]:
    days, day = [], start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += dt.timedelta(days=1)
    return days


def config(slippage_bps=10.0, commission=0.0) -> risk.BacktestConfig:
    return risk.BacktestConfig(
        paper={
            "starting_cash": 100_000,
            "commission_per_order": commission,
            "slippage_bps": slippage_bps,
        },
        limits={"max_position_pct": 100, "max_open_positions": 25},
    )


def add_series(con, ticker, days, closes, opens=None):
    opens = opens or closes
    bars = [
        store.PriceBar(
            ticker=ticker,
            date=day,
            open=opens[index],
            high=max(opens[index], closes[index]),
            low=min(opens[index], closes[index]),
            close=closes[index],
            volume=1_000,
            source=SOURCE,
            available_at=close_of(day),
            ingested_at=close_of(day),
        )
        for index, day in enumerate(days)
    ]
    store.insert_prices_bulk(con, bars)


def replay(con, strategy, days, allowlist=("SPY",), **options):
    return backtest.run(
        strategy, con, config(**options), list(allowlist), SOURCE, days, NOW
    )


# --- fills ---


def test_orders_fill_at_the_next_days_open_never_the_same_bar(con):
    days = weekdays(5)
    add_series(con, "SPY", days, [100, 101, 102, 103, 104], opens=[99, 100.5, 1, 1, 1])

    result = replay(con, BuyAndHoldSPY(), days)

    (fill,) = store.fills_as_of(con, close_of(days[-1]))
    shares = math.floor(100_000 * backtest.CASH_BUFFER / 100)  # sized at day 1's close
    assert fill["quantity"] == shares
    assert fill["price"] == pytest.approx(100.5 * 1.001)  # day 2's open plus slippage
    assert fill["filled_at"].astimezone(store.MARKET_TIMEZONE).date() == days[1]
    assert result.trades == 1


def test_nothing_is_decided_on_the_last_day(con):
    days = weekdays(1)
    add_series(con, "SPY", days, [100])

    result = replay(con, BuyAndHoldSPY(), days)

    assert result.decisions == []
    assert store.orders_as_of(con, NOW) == []


def test_a_buy_that_no_longer_fits_after_a_gap_up_is_cancelled_then_retried(con):
    days = weekdays(4)
    add_series(con, "SPY", days, [100, 120, 120, 120])

    result = replay(con, BuyAndHoldSPY(), days)

    # 990 shares sized at $100 cost more than $100,000 at the $120 open.
    assert result.cancelled == 1
    (fill,) = store.fills_as_of(con, NOW)
    assert fill["quantity"] == math.floor(100_000 * backtest.CASH_BUFFER / 120)
    assert fill["filled_at"].astimezone(store.MARKET_TIMEZONE).date() == days[2]


def test_the_live_kill_switch_does_not_apply_to_backtests(con, halt_path):
    halt_path.write_text("halted", encoding="utf-8")
    days = weekdays(3)
    add_series(con, "SPY", days, [100, 100, 100])

    assert replay(con, BuyAndHoldSPY(), days).trades == 1


# --- benchmark ---


def test_buy_and_hold_matches_spys_return_apart_from_the_known_gaps(con):
    days = weekdays(60)
    closes = [100 * 1.004**n for n in range(60)]
    add_series(con, "SPY", days, closes)

    result = replay(con, BuyAndHoldSPY(), days, slippage_bps=0)
    report = backtest.metrics(result)

    shares = math.floor(100_000 * backtest.CASH_BUFFER / closes[0])
    expected = (100_000 - shares * closes[1] + shares * closes[-1]) / 100_000 - 1
    spy_actual = backtest.spy_return(con, SOURCE, days[0], days[-1], NOW)
    assert report["total_return"] == pytest.approx(expected)
    assert spy_actual == pytest.approx(closes[-1] / closes[0] - 1)
    # Missing day 1 and keeping 1% in cash cost a little of SPY's return.
    assert spy_actual - 0.02 < report["total_return"] < spy_actual


def test_costs_add_up_slippage_and_commission(con):
    days = weekdays(3)
    add_series(con, "SPY", days, [100, 100, 100])

    report = backtest.metrics(replay(con, BuyAndHoldSPY(), days, commission=1.0))

    shares = math.floor(100_000 * backtest.CASH_BUFFER / 100)
    assert report["slippage"] == pytest.approx(shares * 100 * 0.001, abs=0.01)
    assert report["commission"] == 1.0
    assert report["costs"] == pytest.approx(report["slippage"] + 1.0, abs=0.01)


# --- look-ahead ---


class Peeker:
    """A cheating strategy: it reads the store as of the day after the decision."""

    name, survivorship_biased = "peeker", False

    def targets(self, market, context):
        tomorrow = market.t + dt.timedelta(days=1)
        bars = store.prices_as_of(market.con, tomorrow, ["SPY"], market.source)
        latest = max(bars, key=lambda bar: bar["date"])
        today = next(bar for bar in bars if bar["date"] == context.day)
        return {"SPY": 1.0} if latest["close"] > today["close"] else {}


class Recorder:
    """Records the newest close and data time the market shows each day."""

    name, survivorship_biased = "recorder", False

    def __init__(self):
        self.seen = []

    def targets(self, market, context):
        (closes,) = market.closes(["SPY"], 1).values()
        self.seen.append((context.day, closes[-1], market.latest_seen, market.t))


def test_a_strategy_only_ever_sees_prices_up_to_the_decision_day(con):
    days = weekdays(10)
    closes = [float(100 + n) for n in range(10)]
    add_series(con, "SPY", days, closes)
    recorder = Recorder()

    replay(con, recorder, days)

    for (day, close, latest_seen, t), expected in zip(
        recorder.seen, closes, strict=True
    ):
        assert close == expected  # today's close, never tomorrow's
        assert latest_seen <= t


def shocked_copy(tmp_path, days, closes, shock_from: int):
    """A fresh account whose prices from day `shock_from` on are scrambled."""
    con = store.connect(tmp_path / f"shock-{shock_from}.duckdb")
    for ticker, series in closes.items():
        changed = [
            price * (3.0 if (index + len(ticker)) % 2 else 0.2)
            if index >= shock_from
            else price
            for index, price in enumerate(series)
        ]
        add_series(con, ticker, days, changed)
    return con


def decisions_until(result, last_day):
    return [(day, targets) for day, targets in result.decisions if day <= last_day]


def momentum_prices(days):
    closes = {}
    for number in range(6):
        drift = 1 + (number - 2) * 0.003
        closes[f"S{number}"] = [
            100 * drift**n * (1 + 0.02 * math.sin(n + number)) for n in range(len(days))
        ]
    closes["SPY"] = [
        100 * 1.001**n * (1 + 0.03 * math.sin(n / 3)) for n in range(len(days))
    ]
    return closes


class ShortTrend(Trend):
    days = 5  # short, so the fake series can be short; not a tuned value


class ShortMomentum(Momentum):
    lookback_days, top = 10, 2


@pytest.mark.parametrize(
    "make",
    [
        BuyAndHoldSPY,
        ShortTrend,
        lambda: ShortMomentum(["S0", "S1", "S2", "S3", "S4", "S5"]),
    ],
)
def test_changing_future_prices_never_changes_past_decisions(tmp_path, make):
    days = weekdays(45)  # 6 January to 7 March: two month starts
    closes = momentum_prices(days)
    allowlist = list(closes)
    original = shocked_copy(tmp_path, days, closes, shock_from=len(days))
    baseline = replay(original, make(), days, allowlist)
    original.close()

    for shock_from in (15, 30):
        con = shocked_copy(tmp_path, days, closes, shock_from)
        shocked = replay(con, make(), days, allowlist)
        con.close()
        last_unchanged = days[shock_from - 1]
        assert decisions_until(shocked, last_unchanged) == decisions_until(
            baseline, last_unchanged
        )
        assert shocked.equity[:shock_from] == baseline.equity[:shock_from]


def test_the_future_shock_test_catches_a_peeking_strategy(tmp_path):
    days = weekdays(30)
    closes = {"SPY": [100.0 + n for n in range(30)]}  # always rising: peeker buys
    first = shocked_copy(tmp_path, days, closes, shock_from=len(days))
    baseline = replay(first, Peeker(), days)
    first.close()
    con = shocked_copy(tmp_path, days, closes, shock_from=21)  # day 21 falls 80%
    shocked = replay(con, Peeker(), days)
    con.close()

    last_unchanged = days[20]
    assert decisions_until(shocked, last_unchanged) != decisions_until(
        baseline, last_unchanged
    )


# --- strategies in the account ---


def test_trend_sells_to_cash_and_buys_back_on_crossings(con):
    closes = [100.0] * 6 + [90.0] * 3 + [120.0] * 3
    days = weekdays(len(closes))
    add_series(con, "SPY", days, [100.0] * 5 + [110.0] + closes[6:])

    replay(con, ShortTrend(), days)

    sides = [
        (fill["side"], fill["filled_at"].astimezone(store.MARKET_TIMEZONE).date())
        for fill in store.fills_as_of(con, NOW)
    ]
    assert [side for side, _ in sides] == ["buy", "sell", "buy"]
    assert [day for _, day in sides] == [days[6], days[7], days[10]]


def test_momentum_rotates_into_the_new_leaders_each_month(con):
    days = weekdays(70)
    for number, ticker in enumerate(["A", "B", "C", "D"]):
        # A and B lead until March, then C and D take over.
        closes = [
            100 * (1.01 if (number < 2) == (day.month < 3) else 0.995) ** n
            for n, day in enumerate(days)
        ]
        add_series(con, ticker, days, closes)
    add_series(con, "SPY", days, [100.0] * len(days))
    strategy = ShortMomentum(["A", "B", "C", "D"])

    result = replay(con, strategy, days, ["A", "B", "C", "D", "SPY"])

    picks = {day.month: sorted(targets) for day, targets in result.decisions}
    assert picks[2] == ["A", "B"]
    assert picks[4] == ["C", "D"]  # C and D led over the 10 days before April
    april_fill_day = [day for day in days if day.month == 4][1]
    assert sorted(paper.positions(con, close_of(april_fill_day))) == ["C", "D"]


def test_rejected_orders_are_logged_as_risk_events(con):
    days = weekdays(3)
    add_series(con, "SPY", days, [100, 100, 100])

    result = replay(con, BuyAndHoldSPY(), days, allowlist=["QQQ"])

    assert result.rejected == 2  # tried on day 1 and day 2
    events = store.risk_events_as_of(con, NOW)
    assert [event["check_name"] for event in events] == ["allowlist", "allowlist"]


# --- metrics and report ---

D = weekdays(5, start=dt.date(2024, 12, 30))  # 30 Dec 2024 to 3 Jan 2025


def test_metrics_on_a_known_equity_curve():
    curve = list(zip(D, [100.0, 110.0, 99.0, 121.0, 110.0], strict=True))

    assert backtest.max_drawdown(curve) == pytest.approx(99 / 110 - 1)
    assert backtest.yearly_returns(curve) == pytest.approx({2024: 0.10, 2025: 0.0})
    returns = backtest.daily_returns(curve)
    assert returns == pytest.approx([0.1, -0.1, 121 / 99 - 1, 110 / 121 - 1])
    expected = sum(returns) / 4 / _stdev(returns) * math.sqrt(252)
    assert backtest.sharpe(returns) == pytest.approx(expected)
    assert backtest.sharpe([0.01, 0.01]) is None  # no variation: undefined


def _stdev(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def test_report_marks_survivorship_biased_strategies(capsys):
    def row(name, biased):
        equity = list(zip(D, [1.0, 1.1, 1.2, 1.1, 1.3], strict=True))
        return backtest.metrics(backtest.Result(name, biased, equity=equity))

    report = {
        "start": "2024-12-30",
        "end": "2025-01-03",
        "source": SOURCE,
        "spy_actual_return": 0.3,
        "benchmark_tracking_difference": 0.0,
        "survivorship_note": backtest.SURVIVORSHIP_NOTE.format(as_of="2026-12-18"),
        "point_in_time_note": backtest.POINT_IN_TIME_NOTE.format(sources="github:x"),
        "failures_in_period": [
            {"date": "2025-01-02", "ticker": "BUST", "reason": "Filed for bankruptcy."}
        ],
        "strategies": [
            row("buy_and_hold_spy", False),
            row("momentum_current_list", True),
            row("momentum", False),
        ],
    }

    backtest.print_report(report)

    out = capsys.readouterr().out
    assert (
        "momentum_current_list: SURVIVORSHIP-BIASED: universe = S&P 500 members"
        " as of 2026-12-18" in out
    )
    assert "momentum: Picks from the S&P 500 members on each date (github:x)" in out
    assert "buy_and_hold_spy: SURVIVORSHIP" not in out
    assert "2025-01-02 BUST: Filed for bankruptcy. Held by: none" in out
    assert "0% risk-free rate" in out


# --- removed stocks, membership and flags in the account ---


def add_change(con, day, removed, reason, added=None):
    row = {
        "effective_date": day,
        "added_ticker": added,
        "removed_ticker": removed,
        "reason": reason,
        "source": "fake",
        "ingested_at": NOW,
    }
    key = ["effective_date", "added_ticker", "removed_ticker", "source"]
    store.insert_bulk(con, "index_changes", [row], key)


class HoldOne:
    """Buys one ticker on the first day and never trades again."""

    survivorship_biased = False

    def __init__(self, ticker):
        self.ticker, self.name = ticker, "hold_" + ticker

    def targets(self, market, context):
        return None if context.held or context.previous_day else {self.ticker: 1.0}


def test_a_failed_company_is_written_off_at_zero_on_its_removal_date(con):
    days = weekdays(12)
    # Trading stops after day 4 (as SVB's did) and it's removed on day 7.
    add_series(con, "BANK", days[:5], [100.0] * 5)
    add_series(con, "SPY", days, [100.0] * 12)
    add_change(con, days[7], "BANK", "The FDIC placed it into receivership.")

    result = replay(con, HoldOne("BANK"), days, ["BANK", "SPY"])

    (case,) = result.removals
    assert case["kind"] == "failure_written_off"
    assert case["date"] == days[7].isoformat()
    assert case["price"] == 0.0
    assert case["value_at_last_close"] == case["quantity"] * 100.0
    assert paper.positions(con, close_of(days[7])) == {}
    cost = case["quantity"] * 100.0 * 1.001
    assert result.equity[-1][1] == pytest.approx(100_000 - cost)
    assert result.trades == 1  # the write-off isn't a market trade


def test_a_stock_that_stops_trading_is_sold_at_its_last_close(con):
    days = weekdays(12)
    add_series(con, "GONE", days[:4], [100.0, 100.0, 100.0, 120.0])
    add_series(con, "SPY", days, [100.0] * 12)

    result = replay(con, HoldOne("GONE"), days, ["GONE", "SPY"])

    (case,) = result.removals
    assert case["kind"] == "stopped_trading_sold"
    assert case["price"] == 120.0
    assert case["last_trading_day"] == days[3].isoformat()
    # Sold once 5 trading days had passed with no trading.
    assert case["date"] == days[3 + backtest.GONE_AFTER_DAYS].isoformat()


def test_a_bad_price_is_never_used_for_value_or_fills(con):
    days = weekdays(4)
    closes = [100.0, 100.0, -50.0, 100.0]
    add_series(con, "SPY", days, closes, opens=closes)

    result = replay(con, BuyAndHoldSPY(), days)

    (fill,) = store.fills_as_of(con, NOW)
    assert fill["price"] > 0
    assert [b["date"] for b in result.bad_prices] == [days[2]]
    assert result.equity[2][1] > 90_000  # valued at the last good close


def add_members(con, day, tickers):
    rows = [
        {"date": day, "ticker": t, "source": "fake", "ingested_at": NOW}
        for t in tickers
    ]
    store.insert_bulk(con, "membership", rows, ["date", "ticker", "source"])


def test_momentum_never_buys_a_stock_that_is_not_a_member_that_day(con):
    days = weekdays(45)
    tickers = ["A", "B", "C", "D"]
    for number, ticker in enumerate(tickers):
        rate = 1.01 - number * 0.002  # A rises fastest, D slowest
        add_series(con, ticker, days, [100 * rate**n for n in range(45)])
    add_series(con, "SPY", days, [100.0] * 45)
    add_members(con, days[0], ["B", "C", "D", "SPY"])  # A, the leader, isn't in yet
    march = next(day for day in days if day.month == 3)
    add_members(con, march, ["A", "B", "C", "SPY"])  # A joins, D leaves

    result = replay(con, ShortMomentum(), days, [*tickers, "SPY"])

    picks = {day.month: sorted(targets) for day, targets in result.decisions}
    assert picks[2] == ["B", "C"]
    assert picks[3] == ["A", "B"]


def flag_rows(tickers, day, detail):
    return [
        {
            "ticker": ticker,
            "source": SOURCE,
            "date": day,
            "check_name": "big_move",
            "detail": detail,
            "available_at": close_of(day),
            "detected_at": NOW,
        }
        for ticker in tickers
    ]


def test_a_flag_after_a_day_never_changes_decisions_up_to_that_day(tmp_path):
    days = weekdays(45)
    closes = momentum_prices(days)
    tickers = ["S0", "S1", "S2", "S3", "S4", "S5"]
    flag_day = days[30]

    def replay_with(flags, name):
        con = store.connect(tmp_path / f"{name}.duckdb")
        for ticker, series in closes.items():
            add_series(con, ticker, days, series)
        key = ["ticker", "source", "date", "check_name"]
        store.insert_bulk(con, "data_flags", flags, key)
        result = replay(con, ShortMomentum(tickers), days, list(closes))
        con.close()
        return result

    baseline = replay_with([], "clean")
    flagged = replay_with(flag_rows(tickers[:4], flag_day, "test"), "flagged")

    def before(result):
        return [d for d in result.decisions if d[0] < flag_day]

    assert before(flagged) == before(baseline)
    after = [targets for day, targets in flagged.decisions if day >= flag_day]
    assert after
    assert all(not set(targets) & set(tickers[:4]) for targets in after)
