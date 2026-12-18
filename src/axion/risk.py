"""Plain-code limits checked before every paper order.

The limits come from config/axion.toml. The kill switch (axion.kill) writes
data/HALT; while that file exists, every order is rejected.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from axion.settings import REPO

CONFIG_PATH = REPO / "config" / "axion.toml"
HALT_PATH = REPO / "data" / "HALT"


class PaperConfig(BaseModel):
    starting_cash: float = Field(gt=0)
    commission_per_order: float = Field(ge=0)
    slippage_bps: float = Field(ge=0)


class RiskConfig(BaseModel):
    allowlist: list[str]
    max_position_pct: float = Field(gt=0, le=100)
    max_open_positions: int = Field(ge=1)
    # None turns the check off (backtests); the live [risk] section must set it.
    daily_loss_limit_pct: float | None = Field(gt=0)
    order_size_pct: float = Field(gt=0, le=100)


class BacktestLimits(BaseModel):
    """Limits for simulated backtest accounts. The allowlist is the universe."""

    max_position_pct: float = Field(gt=0, le=100)
    max_open_positions: int = Field(ge=1)
    daily_loss_limit_pct: float | None = Field(default=None, gt=0)


class BacktestConfig(BaseModel):
    paper: PaperConfig
    limits: BacktestLimits

    def as_config(self, allowlist: list[str]) -> "Config":
        """A Config that risk.check() accepts, trading only the given tickers."""
        risk = RiskConfig(
            allowlist=allowlist,
            # order_size_pct is used only by run_day; backtests size orders
            # from each strategy's target weights instead.
            order_size_pct=100,
            **self.limits.model_dump(),
        )
        return Config(paper=self.paper, risk=risk)


class Config(BaseModel):
    paper: PaperConfig
    risk: RiskConfig
    backtest: BacktestConfig | None = None


def load_config(path: Path | None = None) -> Config:
    """Read the config file. Raises ValueError, saying what's wrong, if it can't."""
    # The path is looked up when called, not when this file loads, so a
    # change to CONFIG_PATH (as the tests make) takes effect.
    path = path or CONFIG_PATH
    try:
        return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise ValueError(f"{path.name} could not be loaded: {error}") from error


def is_halted(path: Path | None = None) -> bool:
    """True if the kill switch is on. If we can't even check, assume it is."""
    path = path or HALT_PATH
    try:
        return path.exists()
    except OSError:
        return True


@dataclass
class Account:
    """What the checks need to know about the account at decision time."""

    cash: float
    equity: float
    positions: dict[str, int]  # ticker -> shares held
    previous_equity: float | None  # equity at the last run, if any


@dataclass
class Rejection:
    check_name: str
    reason: str


def check(
    ticker: str,
    side: str,
    quantity: int,
    price: float,
    account: Account,
    config: Config | None,
    halted: bool,
    config_error: str | None = None,
) -> Rejection | None:
    """Return why an order must be rejected, or None if every check passes.

    price is the latest close, used to value the order.
    """
    if halted:
        return Rejection("halt", "Trading is halted by the kill switch")
    if config is None:
        return Rejection("config", config_error or "No config loaded")
    limits = config.risk
    if ticker not in limits.allowlist:
        return Rejection("allowlist", f"{ticker} is not on the allowlist")
    held = account.positions.get(ticker, 0)
    if side == "sell":
        if quantity > held:
            return Rejection("long_only", f"Can't sell {quantity}; only {held} held")
        return None  # selling what we own only reduces risk

    value = (held + quantity) * price
    limit = account.equity * limits.max_position_pct / 100
    if value > limit:
        return Rejection(
            "position_size",
            f"{ticker} position would be ${value:,.0f}, over the "
            f"{limits.max_position_pct:g}% limit of ${limit:,.0f}",
        )
    open_tickers = [name for name, shares in account.positions.items() if shares > 0]
    if held == 0 and len(open_tickers) >= limits.max_open_positions:
        return Rejection(
            "open_positions",
            f"Already holding {len(open_tickers)} positions, the maximum",
        )
    if account.previous_equity and limits.daily_loss_limit_pct is not None:
        change_pct = (account.equity / account.previous_equity - 1) * 100
        if change_pct <= -limits.daily_loss_limit_pct:
            return Rejection(
                "daily_loss",
                f"Equity fell {-change_pct:.1f}% since the last run, at or over "
                f"the {limits.daily_loss_limit_pct:g}% limit",
            )
    if quantity * price > account.cash:
        return Rejection(
            "cash",
            f"Order costs ${quantity * price:,.0f}, more than the cash available",
        )
    return None
