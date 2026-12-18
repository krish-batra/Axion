"""Tests for axion.settings."""

from pathlib import Path

from axion.settings import REPO, Settings


def test_default_database_is_in_data_folder():
    # _env_file=None ignores any real .env file, so the test sees the default.
    assert Settings(_env_file=None).db_path == REPO / "data" / "axion.duckdb"


def test_environment_variable_overrides_database_path(monkeypatch, tmp_path):
    monkeypatch.setenv("AXION_DB_PATH", str(tmp_path / "other.duckdb"))

    assert Settings(_env_file=None).db_path == Path(tmp_path / "other.duckdb")
