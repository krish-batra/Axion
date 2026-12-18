"""Fetch news and daily prices from Alpaca into the store.

Only Alpaca's market-data and news endpoints are used. This file never imports
Alpaca's trading client, so it cannot place orders or read accounts.

Run: uv run python -m axion.ingest --tickers AAPL,MSFT --start 2026-11-17 --end 2026-12-17
"""

import argparse
import datetime as dt

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from axion import store
from axion.settings import load_alpaca_settings

# SIP combines trades from every US exchange. IEX, the free alternative, is one
# exchange, with a few percent of the volume.
FEED = DataFeed.SIP
# Unadjusted prices. Split-adjusted prices are rewritten after every later
# split, so a past day's price would contain knowledge from the future.
ADJUSTMENT = Adjustment.RAW
PRICE_SOURCE = "alpaca:sip:raw"
# Without a paid plan, Alpaca refuses SIP data from the last 15 minutes.
SIP_DELAY = dt.timedelta(minutes=15)


def day_bounds(start: dt.date, end: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """From midnight New York time on start to just before midnight after end."""
    first = dt.datetime.combine(start, dt.time(), tzinfo=store.MARKET_TIMEZONE)
    after = dt.datetime.combine(
        end + dt.timedelta(days=1), dt.time(), tzinfo=store.MARKET_TIMEZONE
    )
    # One second earlier, so the next day's bar (stamped at midnight) is excluded.
    return first.astimezone(dt.UTC), (after - dt.timedelta(seconds=1)).astimezone(
        dt.UTC
    )


# --- news ---


def ingest_news(con, client, tickers, start, end, now) -> int:
    """Store new and edited headlines for the tickers. Return how many were added."""
    first, last = day_bounds(start, end)
    request = NewsRequest(symbols=",".join(tickers), start=first, end=last)
    articles = client.get_news(request).data["news"]
    # What we already knew, by story, read the only allowed way: as of now.
    known = {
        (row["source"], row["source_id"]): row for row in store.news_as_of(con, now)
    }
    added = 0
    for article in articles:
        # The text we receive is the latest version, which only existed from
        # the last edit on. Using the later time keeps backtests from seeing
        # edited text before it was written.
        published_at = max(article.created_at, article.updated_at)
        item = store.NewsItem(
            source=f"alpaca:{article.source}",
            source_id=str(article.id),
            headline=article.headline,
            url=article.url or None,
            published_at=published_at,
            ingested_at=now,
            time_source="reported",
        )
        stored = known.get((item.source, item.source_id))
        if stored is not None and (stored["headline"], stored["url"]) == (
            item.headline,
            item.url,
        ):
            continue  # already have this version
        # Either a new story, or one the source edited since we stored it. An
        # edit is added as a new row with its later update time; the old row stays.
        store.insert_news(con, item)
        added += 1
    return added


# --- prices ---


def to_price_bar(bar, source: str, now: dt.datetime) -> store.PriceBar | None:
    """Turn one Alpaca daily bar into a PriceBar, or None if it isn't finished."""
    # Alpaca stamps a daily bar at midnight New York time.
    day = bar.timestamp.astimezone(store.MARKET_TIMEZONE).date()
    available_at = store.daily_bar_available_at(day)
    if available_at > now:
        return None
    return store.PriceBar(
        ticker=bar.symbol,
        date=day,
        open=bar.open,
        high=bar.high,
        low=bar.low,
        close=bar.close,
        volume=int(bar.volume),
        source=source,
        available_at=available_at,
        ingested_at=now,
    )


def ingest_prices(con, client, tickers, start, end, now) -> int:
    """Store new and changed daily bars for the tickers. Return how many were added."""
    first, last = day_bounds(start, end)
    last = min(last, now - SIP_DELAY - dt.timedelta(minutes=1))
    request = StockBarsRequest(
        symbol_or_symbols=tickers,
        timeframe=TimeFrame.Day,
        start=first,
        end=last,
        feed=FEED,
        adjustment=ADJUSTMENT,
    )
    bar_set = client.get_stock_bars(request)
    known = {
        (row["ticker"], row["date"], row["source"]): row
        for row in store.prices_as_of(con, now, tickers, PRICE_SOURCE, start)
    }
    added = 0
    for bars in bar_set.data.values():
        for bar in bars:
            row = to_price_bar(bar, PRICE_SOURCE, now)
            if row is None:
                continue  # today's bar while trading is still going on: incomplete
            stored = known.get((row.ticker, row.date, row.source))
            if stored is not None:
                values = ["open", "high", "low", "close", "volume"]
                if all(stored[name] == getattr(row, name) for name in values):
                    continue  # already have this version
                # The bar changed since we stored it. Alpaca doesn't say when,
                # so the new version counts as known from now.
                row = row.model_copy(update={"available_at": now})
            store.insert_prices(con, [row])
            added += 1
    return added


# --- command line ---


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch Alpaca news and prices.")
    parser.add_argument("--tickers", required=True, help="e.g. AAPL,MSFT,NVDA")
    parser.add_argument("--start", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--end", required=True, type=dt.date.fromisoformat)
    args = parser.parse_args(argv)
    tickers = [
        ticker.strip().upper() for ticker in args.tickers.split(",") if ticker.strip()
    ]
    if args.start > args.end:
        parser.error("--start must not be after --end")

    settings = load_alpaca_settings()
    key = settings.api_key.get_secret_value()
    secret = settings.secret_key.get_secret_value()
    now = dt.datetime.now(dt.UTC)

    con = store.connect()
    try:
        news_added = ingest_news(
            con, NewsClient(key, secret), tickers, args.start, args.end, now
        )
        prices_added = ingest_prices(
            con,
            StockHistoricalDataClient(key, secret),
            tickers,
            args.start,
            args.end,
            now,
        )
    finally:
        con.close()
    print(f"Added {news_added} headlines and {prices_added} price bars.")


if __name__ == "__main__":
    main()
