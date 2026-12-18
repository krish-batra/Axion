"""The kill switch.

uv run python -m axion.kill            halt all paper trading
uv run python -m axion.kill --resume   resume (a person must type RESUME)

Claude never runs --resume (CLAUDE.md). It also can't: it only runs commands
without a keyboard attached, and --resume refuses to run that way.
"""

import argparse
import datetime as dt
import json
import sys

from axion import risk, store


def halt(reason: str, now: dt.datetime) -> None:
    risk.HALT_PATH.parent.mkdir(parents=True, exist_ok=True)
    risk.HALT_PATH.write_text(
        json.dumps({"halted_at": now.isoformat(), "reason": reason}), encoding="utf-8"
    )
    log("halt", reason, now)
    print(f"HALTED. Every order will be rejected until you run --resume. ({reason})")


def resume(now: dt.datetime) -> None:
    if not risk.is_halted():
        print("Not halted; nothing to resume.")
        return
    if not sys.stdin.isatty():
        raise SystemExit(
            "--resume must be run by a person at a keyboard, not by a program."
        )
    if input("Type RESUME to allow paper trading again: ").strip() != "RESUME":
        raise SystemExit("Not resumed.")
    risk.HALT_PATH.unlink()
    log("resume", "Resumed by the user at the keyboard", now)
    print("Resumed. Orders will be checked against the limits again.")


def log(kind: str, reason: str, now: dt.datetime) -> None:
    con = store.connect()
    try:
        store.insert_risk_event(con, now, kind, reason, now)
    finally:
        con.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Halt or resume paper trading.")
    parser.add_argument("--resume", action="store_true", help="lift the halt")
    parser.add_argument("--reason", default="Halted by the user", help="why")
    args = parser.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    if args.resume:
        resume(now)
    else:
        halt(args.reason, now)


if __name__ == "__main__":
    main()
