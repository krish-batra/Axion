"""A simulated paper account kept in the local database. No real broker.

Orders fill at the open of the first trading day after they were decided, so
an order can never use a price from the bar it was decided on. Positions and
cash are worked out from the fills and the cash ledger, never stored twice.
"""

import datetime as dt

from axion import store
from axion.risk import PaperConfig

MARKET_OPEN = dt.time(9, 30)
# How far back to look for a ticker's latest close. A held stock with no price
# for this long is an error, not something to value at an old price.
CLOSE_LOOKBACK = dt.timedelta(days=30)


def open_account(con, starting_cash: float, at: dt.datetime, now: dt.datetime):
    store.insert_cash(con, at, starting_cash, "deposit", None, now)


def has_account(con, t: dt.datetime) -> bool:
    return any(row["kind"] == "deposit" for row in store.cash_as_of(con, t))


def cash(con, t: dt.datetime) -> float:
    return sum(row["amount"] for row in store.cash_as_of(con, t))


def positions(con, t: dt.datetime) -> dict[str, int]:
    """Shares held per ticker at time t, from the fills."""
    held: dict[str, int] = {}
    for fill in store.fills_as_of(con, t):
        change = fill["quantity"] if fill["side"] == "buy" else -fill["quantity"]
        held[fill["ticker"]] = held.get(fill["ticker"], 0) + change
    return {ticker: shares for ticker, shares in held.items() if shares != 0}


def latest_closes(
    con, t: dt.datetime, tickers: list[str] | None = None, source: str | None = None
) -> dict[str, float]:
    """The most recent close known at t, per ticker (from one source, if given)."""
    closes: dict[str, tuple[dt.date, float]] = {}
    start = (t - CLOSE_LOOKBACK).date()
    for bar in store.prices_as_of(con, t, tickers, source, start):
        if bar["close"] <= 0:
            continue  # a bad price (see quality.py): keep the last good one
        if bar["ticker"] not in closes or bar["date"] > closes[bar["ticker"]][0]:
            closes[bar["ticker"]] = (bar["date"], bar["close"])
    return {ticker: close for ticker, (_, close) in closes.items()}


def equity(con, t: dt.datetime, source: str | None = None) -> float:
    """Cash plus the value of all shares at the latest close."""
    held = positions(con, t)
    closes = latest_closes(con, t, list(held), source)
    missing = [ticker for ticker in held if ticker not in closes]
    if missing:
        raise ValueError(f"No price known at {t} for held tickers: {missing}")
    return cash(con, t) + sum(
        shares * closes[ticker] for ticker, shares in held.items()
    )


def place_order(con, ticker, side, quantity, decided_at, reason, now) -> int:
    return store.insert_order(con, ticker, side, quantity, decided_at, reason, now)


def fill_pending(
    con,
    config: PaperConfig,
    t: dt.datetime,
    now: dt.datetime,
    halted: bool,
    source: str | None = None,
) -> list[str]:
    """Fill or cancel pending orders using what is known at t. Return notes."""
    notes = []
    pending = [
        order for order in store.orders_as_of(con, t) if order["status"] == "pending"
    ]
    if not pending:
        return notes
    earliest = min(order["decided_at"] for order in pending)
    bars = store.prices_as_of(
        con,
        t,
        tickers=sorted({order["ticker"] for order in pending}),
        source=source,
        start=earliest.astimezone(store.MARKET_TIMEZONE).date(),
    )
    for order in pending:
        label = f"{order['side']} {order['quantity']} {order['ticker']}"
        if halted:
            cancel(con, order, t, now, "Trading halted by the kill switch")
            notes.append(f"Cancelled {label}: trading is halted")
            continue
        # The next bar strictly after the decision day, if it's known yet.
        decided_day = order["decided_at"].astimezone(store.MARKET_TIMEZONE).date()
        later = [
            bar
            for bar in bars
            if bar["ticker"] == order["ticker"]
            and bar["date"] > decided_day
            and bar["open"] > 0  # never fill at a bad price
        ]
        if not later:
            notes.append(f"Still pending {label}: next open not known yet")
            continue
        bar = min(later, key=lambda bar: bar["date"])
        slippage = config.slippage_bps / 10_000
        # Slippage always works against us: buys cost more, sells get less.
        price = bar["open"] * (1 + slippage if order["side"] == "buy" else 1 - slippage)
        filled_at = dt.datetime.combine(
            bar["date"], MARKET_OPEN, tzinfo=store.MARKET_TIMEZONE
        ).astimezone(dt.UTC)
        commission = config.commission_per_order
        value = price * order["quantity"]

        if order["side"] == "buy" and value + commission > cash(con, filled_at):
            cancel(con, order, t, now, "Not enough cash at the fill price")
            notes.append(f"Cancelled {label}: not enough cash at ${price:.2f}")
            continue
        if order["side"] == "sell" and order["quantity"] > positions(
            con, filled_at
        ).get(order["ticker"], 0):
            cancel(con, order, t, now, "Not enough shares to sell")
            notes.append(f"Cancelled {label}: not enough shares")
            continue

        store.insert_fill(con, order, price, commission, filled_at, now)
        amount = -value if order["side"] == "buy" else value
        store.insert_cash(con, filled_at, amount, "trade", order["id"], now)
        if commission:
            store.insert_cash(
                con, filled_at, -commission, "commission", order["id"], now
            )
        store.insert_order_event(con, order["id"], "filled", filled_at, None, now)
        notes.append(f"Filled {label} at ${price:.2f} on {bar['date']}")
    return notes


def cancel(con, order: dict, t, now, reason: str) -> None:
    store.insert_order_event(con, order["id"], "cancelled", t, reason, now)
    store.insert_risk_event(
        con,
        t,
        "cancelled",
        reason,
        now,
        ticker=order["ticker"],
        side=order["side"],
        quantity=order["quantity"],
    )


def close_position(con, ticker, quantity, price, at, reason, now) -> None:
    """Sell a whole position at a given price, outside the market.

    Used by backtests when a held stock leaves the market: at its last close if
    it stopped trading, or at $0 if the company failed.
    """
    # Decided a moment before the fill, so the "pending" and "filled" statuses
    # can't share a time and the latest one is always "filled".
    decided_at = at - dt.timedelta(seconds=1)
    order_id = store.insert_order(
        con, ticker, "sell", quantity, decided_at, reason, now
    )
    order = {"id": order_id, "ticker": ticker, "side": "sell", "quantity": quantity}
    store.insert_fill(con, order, price, 0.0, at, now)
    store.insert_cash(con, at, price * quantity, "trade", order_id, now)
    store.insert_order_event(con, order_id, "filled", at, reason, now)
