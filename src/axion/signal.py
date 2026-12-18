"""A deliberately simple placeholder trading rule.

Earnings news reported as fact with a positive tone means buy, and with a
negative tone means sell (or avoid). Everything else is ignored. Facts are read
only through facts_as_of, so a signal can't use news not yet known.
"""

import datetime as dt
from dataclasses import dataclass

from axion import store
from axion.tickers import resolve


@dataclass
class Signal:
    ticker: str
    action: str  # "buy" or "sell"
    headline: str


def signals(
    con,
    since: dt.datetime | None,
    t: dt.datetime,
    model_digest: str,
    prompt_commit: str,
) -> tuple[list[Signal], list[str]]:
    """Signals from facts that became known after `since`, up to t.

    A fact becomes known when its headline is published and it is extracted,
    whichever is later. Returns the signals and notes on anything skipped.
    """
    found: dict[str, list[Signal]] = {}
    notes = []
    for fact in store.facts_as_of(con, t, model_digest, prompt_commit):
        known_at = max(fact["published_at"], fact["extracted_at"])
        if since is not None and known_at <= since:
            continue  # used by an earlier run
        if fact["status"] != "ok" or fact["event_type"] != "earnings":
            continue
        if not fact["is_fact"]:
            notes.append(f"Ignored rumor: {fact['headline']}")
            continue
        action = {"positive": "buy", "negative": "sell"}.get(fact["tone"])
        if action is None:
            continue  # neutral or mixed earnings news: no signal
        for company in fact["companies"]:
            ticker = resolve(company)
            if ticker is None:
                notes.append(f"No ticker for {company!r}: {fact['headline']}")
                continue
            found.setdefault(ticker, []).append(
                Signal(ticker, action, fact["headline"])
            )

    result = []
    for ticker, ticker_signals in sorted(found.items()):
        if len({signal.action for signal in ticker_signals}) > 1:
            notes.append(f"Skipped {ticker}: buy and sell signals in the same run")
            continue
        result.append(ticker_signals[0])  # several alike: act once
    return result, notes
