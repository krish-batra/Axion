"""Data checks: flag price bars that are probably wrong.

Three checks, run on every ticker's bars:
- non_positive: an open, high, low or close of zero or below. A share price
  can't be negative; adjusted prices sometimes are when a provider mishandles a
  spin-off.
- big_move: a close more than 40% above or below the day before. Real crashes
  do this too (and stay flagged), but so does a reused ticker symbol, when one
  company's history runs straight into another's.
- stale: 10 or more bars in a row with zero volume or an unchanged close. This
  is what filler bars look like: DOW sat at exactly $66.65 with no trading for
  19 months, between the old Dow Chemical and today's Dow Inc.

A flag is dated on the bar that shows the problem, and is available from that
bar's close: it uses nothing a trader couldn't have seen that evening. For a
stale run that is the 10th bar, since only then is the run long enough.

Stock-picking strategies skip a ticker while a flagged bar is inside the window
they look at. Prices are still used to value stocks already held.

Run: uv run python -m axion.quality
"""

import datetime as dt
from collections import Counter

from axion import store

BIG_MOVE = 0.40
STALE_RUN = 10


def find_flags(bars: list[dict], now: dt.datetime) -> list[dict]:
    """Flags for bars sorted by ticker, then date (as prices_as_of returns them)."""
    flags = []

    def flag(bar, check_name, detail):
        flags.append(
            {
                "ticker": bar["ticker"],
                "source": bar["source"],
                "date": bar["date"],
                "check_name": check_name,
                "detail": detail,
                "available_at": store.daily_bar_available_at(bar["date"]),
                "detected_at": now,
            }
        )

    previous = None
    run = 0  # stale bars in a row, ending at the current bar
    for bar in bars:
        if previous is not None and previous["ticker"] != bar["ticker"]:
            previous, run = None, 0
        prices = [bar["open"], bar["high"], bar["low"], bar["close"]]
        if min(prices) <= 0:
            flag(bar, "non_positive", f"close {bar['close']:.2f}")
        if previous is not None and previous["close"] > 0 and bar["close"] > 0:
            change = bar["close"] / previous["close"] - 1
            if abs(change) > BIG_MOVE:
                flag(
                    bar,
                    "big_move",
                    f"{change:+.0%} from {previous['close']:.2f} to {bar['close']:.2f}",
                )
        unchanged = previous is not None and bar["close"] == previous["close"]
        run = run + 1 if bar["volume"] == 0 or unchanged else 0
        if run >= STALE_RUN:
            flag(bar, "stale", f"{run} bars without trading or a price change")
        previous = bar
    return flags


def check_source(con, source: str, now: dt.datetime) -> list[dict]:
    """Run the checks on one price source and store new flags. Return them all."""
    bars = store.prices_as_of(con, now, source=source)
    flags = find_flags(bars, now)
    store.insert_bulk(
        con, "data_flags", flags, ["ticker", "source", "date", "check_name"]
    )
    return flags


def print_summary(flags: list[dict]) -> None:
    print(f"{len(flags)} flagged bars")
    for check_name, count in sorted(Counter(f["check_name"] for f in flags).items()):
        tickers = sorted({f["ticker"] for f in flags if f["check_name"] == check_name})
        print(f"  {check_name}: {count} bars in {len(tickers)} tickers")
    by_ticker: dict[str, list[dict]] = {}
    for f in flags:
        by_ticker.setdefault(f["ticker"], []).append(f)
    for ticker, found in sorted(by_ticker.items()):
        kinds = Counter(f["check_name"] for f in found)
        first = found[0]
        summary = ", ".join(f"{name} x{count}" for name, count in sorted(kinds.items()))
        print(f"  {ticker:6} {summary}; first {first['date']}: {first['detail']}")


def main() -> None:
    from axion.backtest import latest_snapshot

    now = dt.datetime.now(dt.UTC)
    con = store.connect()
    try:
        source = latest_snapshot(con, now)
        print(f"Checking {source}")
        flags = check_source(con, source, now)
    finally:
        con.close()
    print_summary(flags)


if __name__ == "__main__":
    main()
