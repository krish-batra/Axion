"""Load years of daily prices for the whole universe, in batches.

Two copies of every bar are stored:
- raw prices (alpaca:sip:raw), the same source the daily ingest uses, and
- one adjusted snapshot (alpaca:sip:all@<date>): prices corrected for splits
  and dividends as of the day it was fetched. Backtests use this one.

Adjusted prices are rewritten after every later split or dividend, so the
snapshot holds knowledge from after each bar's date. Its price *levels* must
never be used. Ratios between two days (returns) are what the adjustment is
for, and they don't change unless a split or dividend falls between those two
days. So strategies use adjusted prices only as ratios (see CLAUDE.md). Each
snapshot bar is marked available at its own day's close, and it is never
revised: a later backfill makes a new snapshot with a new date.

The backfill is resumable. Each finished batch is recorded, and a rerun skips
those tickers. A batch that stopped halfway is simply fetched again; bars
already stored are skipped, so nothing is duplicated.

Only Alpaca's market-data endpoint is used: no trading or account calls.

Run: uv run python -m axion.backfill
"""

import argparse
import datetime as dt
import time

from alpaca.data.enums import Adjustment
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from axion import ingest, store
from axion.settings import load_alpaca_settings

# The free plan's SIP history starts here (checked against Alpaca's docs and a
# test request).
FIRST_DAY = dt.date(2016, 1, 4)
BATCH_SIZE = 50
# Alpaca allows 200 requests a minute. A batch of 50 tickers over ten years is
# about 14 requests of 10,000 bars, so a short pause keeps us well under.
PAUSE_SECONDS = 2.0


SNAPSHOT_PREFIX = "alpaca:sip:all@"


def adjusted_source(snapshot_day: dt.date) -> str:
    return SNAPSHOT_PREFIX + snapshot_day.isoformat()


def fetch(client, tickers, first, last, adjustment) -> dict:
    request = StockBarsRequest(
        symbol_or_symbols=tickers,
        timeframe=TimeFrame.Day,
        start=first,
        end=last,
        feed=ingest.FEED,
        adjustment=adjustment,
    )
    return dict(client.get_stock_bars(request).data)


def backfill_source(
    con, client, tickers, source, adjustment, start, end, now, pause=PAUSE_SECONDS
):
    """Fetch and store bars for tickers not yet done for this source and range.

    Return (bars added, tickers fetched).
    """
    # Done means recorded as finished and actually holding bars: a ticker that
    # once came back empty (DOW, before the fix below) is tried again.
    has_bars = store.tickers_with_prices(con, now, source)
    done = {
        row["ticker"]
        for row in store.backfill_progress_as_of(con, now)
        if row["source"] == source
        and row["start_date"] == start
        and row["end_date"] == end
        and row["ticker"] in has_bars
    }
    todo = [ticker for ticker in tickers if ticker not in done]
    first, last = ingest.day_bounds(start, end)
    last = min(last, now - ingest.SIP_DELAY - dt.timedelta(minutes=1))
    added = 0
    for number, index in enumerate(range(0, len(todo), BATCH_SIZE)):
        if number and pause:
            time.sleep(pause)
        batch = todo[index : index + BATCH_SIZE]
        data = fetch(client, batch, first, last, adjustment)
        # Alpaca sometimes leaves a ticker out of a many-ticker answer (DOW
        # did). Ask for each missing ticker on its own before giving up.
        for ticker in [ticker for ticker in batch if not data.get(ticker)]:
            data.update(fetch(client, [ticker], first, last, adjustment))
        empty = [ticker for ticker in batch if not data.get(ticker)]
        if empty:
            print(f"  {source}: no bars for {', '.join(empty)}; not marked done")
        rows = [
            row
            for bars in data.values()
            for bar in bars
            if (row := ingest.to_price_bar(bar, source, now)) is not None
        ]
        added += store.insert_prices_bulk(con, rows)
        finished = [ticker for ticker in batch if ticker not in empty]
        store.insert_backfill_done(con, finished, source, start, end, now)
        print(f"  {source}: {index + len(batch)}/{len(todo)} tickers")
    return added, len(todo)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backfill daily prices.")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=FIRST_DAY)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=None)
    parser.add_argument(
        "--snapshot",
        type=dt.date.fromisoformat,
        default=None,
        help="date of the adjusted snapshot to fill (default: today)",
    )
    args = parser.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    today = now.astimezone(store.MARKET_TIMEZONE).date()
    end = args.end or today
    snapshot = args.snapshot or today

    settings = load_alpaca_settings()
    client = StockHistoricalDataClient(
        settings.api_key.get_secret_value(),
        settings.secret_key.get_secret_value(),
    )
    con = store.connect()
    try:
        # Today's members, plus every company that was a member since prices start.
        today = [row["ticker"] for row in store.universe_as_of(con, now)]
        if not today:
            raise SystemExit(
                "No universe stored yet: run uv run python -m axion.universe"
            )
        past = store.member_tickers_between(con, now, args.start)
        tickers = sorted(set(today) | set(past))
        for source, adjustment in [
            (ingest.PRICE_SOURCE, Adjustment.RAW),
            (adjusted_source(snapshot), Adjustment.ALL),
        ]:
            added, fetched = backfill_source(
                con, client, tickers, source, adjustment, args.start, end, now
            )
            print(f"{source}: {added} bars added for {fetched} tickers")
    finally:
        con.close()


if __name__ == "__main__":
    main()
