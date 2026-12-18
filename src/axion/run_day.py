"""Run one trading day of the paper account.

Run: uv run python -m axion.run_day --date 2026-12-17

The decision is made at that day's close plus the data lag (4:30 pm New York),
when that day's prices first become available:
  fill pending orders -> value the account -> facts -> signals -> risk checks
  -> new orders (filled at the next day's open) -> report.
"""

import argparse
import datetime as dt
import math
from dataclasses import dataclass, field

from axion import paper, risk, store
from axion.enrich import prompt_commit
from axion.evaluate import model_digest
from axion.ingest import PRICE_SOURCE
from axion.signal import signals


@dataclass
class Report:
    day: dt.date
    decided_at: dt.datetime
    halted: bool
    fills: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    placed: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    positions: dict[str, int] = field(default_factory=dict)
    cash: float = 0.0
    equity: float = 0.0
    previous_equity: float | None = None


def run_day(
    con,
    day: dt.date,
    now: dt.datetime,
    model_digest: str,
    prompt_commit: str,
    config_path=None,
) -> Report:
    t = store.daily_bar_available_at(day)
    if t > now:
        raise SystemExit(f"{day} can't be run until {t:%Y-%m-%d %H:%M} UTC")
    runs = store.runs_as_of(con, now)
    if runs and runs[-1]["run_date"] >= day:
        raise SystemExit(
            f"Already ran up to {runs[-1]['run_date']}; dates must move forward"
        )
    todays = store.prices_as_of(con, t, source=PRICE_SOURCE, start=day)
    if not any(bar["date"] == day for bar in todays):
        raise SystemExit(f"No prices for {day}: not a trading day, or not ingested")

    try:
        config, config_error = risk.load_config(config_path or risk.CONFIG_PATH), None
    except ValueError as error:
        config, config_error = None, str(error)
    halted = risk.is_halted()
    report = Report(day, t, halted)

    if not paper.has_account(con, t):
        if config is None:
            raise SystemExit(f"Can't open the account: {config_error}")
        paper.open_account(con, config.paper.starting_cash, t, now)
    if config is not None:
        report.fills = paper.fill_pending(
            con, config.paper, t, now, halted, PRICE_SOURCE
        )

    held = paper.positions(con, t)
    account = risk.Account(
        cash=paper.cash(con, t),
        equity=paper.equity(con, t, PRICE_SOURCE),
        positions=held,
        previous_equity=runs[-1]["equity"] if runs else None,
    )
    since = runs[-1]["decided_at"] if runs else None
    found, report.notes = signals(con, since, t, model_digest, prompt_commit)
    wanted = set(held) | {signal.ticker for signal in found}
    closes = paper.latest_closes(con, t, sorted(wanted), PRICE_SOURCE)

    for signal in found:
        report.signals.append(f"{signal.action} {signal.ticker}: {signal.headline}")
        price = closes.get(signal.ticker)
        if price is None:
            report.notes.append(f"No price for {signal.ticker}; signal skipped")
            continue
        if signal.action == "sell":
            quantity = held.get(signal.ticker, 0)
            if quantity == 0:
                report.notes.append(f"Avoid {signal.ticker}: nothing held to sell")
                continue
        else:
            # Order size is set by this code from the config, never by the LLM.
            size_pct = config.risk.order_size_pct if config else 0
            quantity = math.floor(account.equity * size_pct / 100 / price)
            if quantity == 0 and config is not None:
                report.notes.append(f"{signal.ticker}: order size rounds to 0 shares")
                continue
        label = f"{signal.action} {quantity} {signal.ticker}"
        rejection = risk.check(
            signal.ticker,
            signal.action,
            quantity,
            price,
            account,
            config,
            halted,
            config_error,
        )
        if rejection:
            store.insert_risk_event(
                con,
                t,
                "rejected",
                rejection.reason,
                now,
                check_name=rejection.check_name,
                ticker=signal.ticker,
                side=signal.action,
                quantity=quantity,
            )
            report.blocked.append(f"{label}: {rejection.reason}")
            continue
        paper.place_order(
            con, signal.ticker, signal.action, quantity, t, signal.headline, now
        )
        report.placed.append(f"{label} (fills at the next open)")

    report.positions = held
    report.cash = account.cash
    report.equity = account.equity
    report.previous_equity = account.previous_equity
    store.insert_run(con, day, t, account.equity, now)
    return report


def print_report(report: Report) -> None:
    print(f"=== {report.day} (decided {report.decided_at:%Y-%m-%d %H:%M} UTC) ===")
    if report.halted:
        print("HALTED: every order is rejected until you run axion.kill --resume")

    def section(title: str, lines: list[str]) -> None:
        print(f"{title}:")
        for line in lines or ["none"]:
            print(f"  {line}")

    section("Fills", report.fills)
    section("Signals", report.signals)
    section("Orders placed", report.placed)
    section("Orders blocked", report.blocked)
    section("Notes", report.notes)
    held = [f"{ticker} {shares}" for ticker, shares in sorted(report.positions.items())]
    print(f"Positions: {', '.join(held) or 'none'}")
    change = ""
    if report.previous_equity:
        change = f" ({(report.equity / report.previous_equity - 1) * 100:+.2f}%)"
    print(f"Cash ${report.cash:,.2f} | Equity ${report.equity:,.2f}{change}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one paper-trading day.")
    parser.add_argument("--date", required=True, type=dt.date.fromisoformat)
    args = parser.parse_args(argv)

    con = store.connect()
    try:
        report = run_day(
            con, args.date, dt.datetime.now(dt.UTC), model_digest(), prompt_commit()
        )
    finally:
        con.close()
    print_report(report)


if __name__ == "__main__":
    main()
