"""Tests for axion.quality, on small fake bars."""

import datetime as dt

from axion import quality, store

NOW = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
DAYS = [dt.date(2025, 1, 6) + dt.timedelta(days=n) for n in range(30)]


def bars(ticker, closes, volumes=None, opens=None):
    return [
        {
            "ticker": ticker,
            "source": "adjusted",
            "date": DAYS[index],
            "open": (opens or closes)[index],
            "high": max(close, (opens or closes)[index]),
            "low": min(close, (opens or closes)[index]),
            "close": close,
            "volume": (volumes or [1000] * len(closes))[index],
        }
        for index, close in enumerate(closes)
    ]


def checks(flags):
    return [(f["ticker"], f["date"], f["check_name"]) for f in flags]


def wiggle(count, start=100.0):
    return [start + (n % 3) for n in range(count)]  # normal, slightly moving prices


def test_normal_prices_are_not_flagged():
    assert quality.find_flags(bars("OK", wiggle(30)), NOW) == []


def test_a_zero_or_negative_price_is_flagged():
    closes = wiggle(5)
    closes[2] = -42.0
    assert ("BAD", DAYS[2], "non_positive") in checks(
        quality.find_flags(bars("BAD", closes), NOW)
    )


def test_a_move_over_40_percent_is_flagged_and_40_percent_is_not():
    up = quality.find_flags(bars("UP", [100.0, 141.0, 141.5]), NOW)
    down = quality.find_flags(bars("DOWN", [100.0, 59.0, 59.5]), NOW)
    edge = quality.find_flags(bars("EDGE", [100.0, 140.0, 140.5]), NOW)

    assert checks(up) == [("UP", DAYS[1], "big_move")]
    assert checks(down) == [("DOWN", DAYS[1], "big_move")]
    assert edge == []


def test_a_stale_run_is_flagged_from_its_10th_bar():
    closes = wiggle(5) + [66.65] * 15 + wiggle(10)
    flags = quality.find_flags(bars("DOW", closes), NOW)

    stale = [f["date"] for f in flags if f["check_name"] == "stale"]
    # Bars 5-19 repeat the same close; the run of unchanged bars starts at bar 6.
    assert stale[0] == DAYS[6 + quality.STALE_RUN - 1]
    assert stale[-1] == DAYS[19]


def test_zero_volume_counts_as_stale():
    volumes = [1000] * 5 + [0] * 12 + [1000] * 3
    flags = quality.find_flags(bars("HALT", wiggle(20), volumes=volumes), NOW)
    assert next(f["date"] for f in flags if f["check_name"] == "stale") == DAYS[14]


def test_checks_restart_for_each_ticker():
    rows = bars("AAA", [100.0] * 3) + bars("BBB", [10.0] * 3)
    assert quality.find_flags(rows, NOW) == []  # no jump from AAA's close to BBB's


def test_a_flag_is_available_from_its_bars_close():
    (flag,) = quality.find_flags(bars("UP", [100.0, 150.0]), NOW)
    assert flag["available_at"] == store.daily_bar_available_at(DAYS[1])


def test_check_source_stores_flags_once(tmp_path):
    con = store.connect(tmp_path / "test.duckdb")
    rows = [
        store.PriceBar(
            **{k: v for k, v in bar.items() if k != "source"},
            source="adjusted",
            available_at=store.daily_bar_available_at(bar["date"]),
            ingested_at=NOW,
        )
        for bar in bars("UP", [100.0, 150.0, 151.0])
    ]
    store.insert_prices_bulk(con, rows)

    quality.check_source(con, "adjusted", NOW)
    quality.check_source(con, "adjusted", NOW)  # rerun adds nothing

    flags = store.flags_as_of(con, NOW, "adjusted")
    assert checks(flags) == [("UP", DAYS[1], "big_move")]
    before = store.daily_bar_available_at(DAYS[1]) - dt.timedelta(seconds=1)
    assert store.flags_as_of(con, before, "adjusted") == []
    con.close()
