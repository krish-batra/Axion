"""Tests for axion.settings."""

from pathlib import Path

import pytest

from axion.settings import REPO, Settings, load_alpaca_settings

ALPACA_NAMES = ["ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_PAPER"]


@pytest.fixture
def alpaca_env(monkeypatch):
    """Start with no Alpaca variables, whatever this computer has set."""
    for name in ALPACA_NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_default_database_is_in_data_folder():
    # _env_file=None ignores any real .env file, so the test sees the default.
    assert Settings(_env_file=None).db_path == REPO / "data" / "axion.duckdb"


def test_environment_variable_overrides_database_path(monkeypatch, tmp_path):
    monkeypatch.setenv("AXION_DB_PATH", str(tmp_path / "other.duckdb"))

    assert Settings(_env_file=None).db_path == Path(tmp_path / "other.duckdb")


def test_alpaca_keys_load_and_stay_hidden(alpaca_env):
    alpaca_env.setenv("ALPACA_API_KEY", "fake-key-123")
    alpaca_env.setenv("ALPACA_SECRET_KEY", "fake-secret-456")
    alpaca_env.setenv("ALPACA_PAPER", "true")

    settings = load_alpaca_settings(env_file=None)

    assert settings.api_key.get_secret_value() == "fake-key-123"
    assert settings.paper is True
    # Printing the settings shows stars, not the keys.
    assert "fake-key-123" not in repr(settings)
    assert "fake-secret-456" not in str(settings)


def test_missing_alpaca_keys_name_the_variables_but_not_values(alpaca_env):
    alpaca_env.setenv("ALPACA_API_KEY", "fake-key-123")

    with pytest.raises(SystemExit) as stop:
        load_alpaca_settings(env_file=None)

    message = str(stop.value)
    assert "ALPACA_SECRET_KEY is missing" in message
    assert "ALPACA_PAPER is missing" in message
    assert "fake-key-123" not in message


def test_live_trading_setting_is_refused(alpaca_env):
    alpaca_env.setenv("ALPACA_API_KEY", "fake-key-123")
    alpaca_env.setenv("ALPACA_SECRET_KEY", "fake-secret-456")
    alpaca_env.setenv("ALPACA_PAPER", "false")

    with pytest.raises(SystemExit, match="ALPACA_PAPER must be true"):
        load_alpaca_settings(env_file=None)
