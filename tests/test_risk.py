"""Tests for axion.risk: each limit, the kill switch and the config file."""

import pytest
from conftest import TEST_CONFIG

from axion import risk


@pytest.fixture
def config(config_path):
    return risk.load_config(config_path)


def account(**changes) -> risk.Account:
    fields = {
        "cash": 100_000.0,
        "equity": 100_000.0,
        "positions": {},
        "previous_equity": None,
    }
    return risk.Account(**{**fields, **changes})


def check(config, ticker="AAPL", side="buy", quantity=10, price=100.0, **changes):
    halted = changes.pop("halted", False)
    return risk.check(ticker, side, quantity, price, account(**changes), config, halted)


def test_a_normal_order_passes(config):
    assert check(config) is None


def test_kill_switch_rejects_buys_and_sells(config):
    for side in ["buy", "sell"]:
        rejection = check(config, side=side, halted=True, positions={"AAPL": 50})
        assert rejection.check_name == "halt"


def test_kill_switch_wins_over_every_other_check(config):
    # Even an order that breaks every other limit is reported as halted first.
    rejection = check(config, ticker="TSLA", quantity=10_000, halted=True)
    assert rejection.check_name == "halt"


def test_ticker_must_be_on_allowlist(config):
    assert check(config, ticker="TSLA").check_name == "allowlist"


def test_long_only_cant_sell_more_than_held(config):
    assert check(config, side="sell", positions={"AAPL": 5}).check_name == "long_only"
    assert check(config, side="sell", quantity=5, positions={"AAPL": 5}) is None


def test_position_size_limit(config):
    # 10% of $100,000 is $10,000: 100 shares at $100 is exactly at the limit.
    assert check(config, quantity=100) is None
    rejection = check(config, quantity=101)
    assert rejection.check_name == "position_size"
    assert "10% limit" in rejection.reason


def test_position_size_counts_shares_already_held(config):
    rejection = check(config, quantity=60, positions={"AAPL": 50})
    assert rejection.check_name == "position_size"


def test_max_open_positions(config):
    full = {"MSFT": 10, "NVDA": 10}  # the test config allows 2
    assert check(config, positions=full).check_name == "open_positions"
    # Adding to a ticker already held doesn't open a new position.
    assert check(config, positions={"AAPL": 10, "MSFT": 10}) is None


def test_daily_loss_limit_blocks_buys_but_not_sells(config):
    down_2_pct = {"equity": 98_000.0, "previous_equity": 100_000.0}
    assert check(config, **down_2_pct).check_name == "daily_loss"
    assert check(config, side="sell", positions={"AAPL": 10}, **down_2_pct) is None
    assert check(config, equity=98_500.0, previous_equity=100_000.0) is None


def test_no_buying_on_credit(config):
    assert check(config, quantity=50, cash=4_000.0).check_name == "cash"


def test_missing_config_rejects_everything():
    rejection = risk.check(
        "AAPL", "sell", 1, 100.0, account(), None, False, "axion.toml missing"
    )
    assert rejection.check_name == "config"


def test_loads_the_real_config_file():
    config = risk.load_config()
    assert config.risk.allowlist == ["AAPL", "MSFT", "NVDA"]
    assert config.paper.starting_cash == 100_000


@pytest.mark.parametrize(
    "broken",
    [
        "not = [valid toml",
        TEST_CONFIG.replace("max_position_pct = 10", "max_position_pct = -1"),
        TEST_CONFIG.replace("[risk]", "[limits]"),
    ],
)
def test_invalid_config_is_an_error(tmp_path, broken):
    path = tmp_path / "axion.toml"
    path.write_text(broken, encoding="utf-8")

    with pytest.raises(ValueError, match="could not be loaded"):
        risk.load_config(path)


def test_missing_config_file_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="could not be loaded"):
        risk.load_config(tmp_path / "nope.toml")


def test_is_halted_follows_the_flag_file(halt_path):
    assert not risk.is_halted()
    halt_path.write_text("{}")
    assert risk.is_halted()
