"""Project settings, read from environment variables or the .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO = Path(__file__).parents[2]


class Settings(BaseSettings):
    # AXION_DB_PATH in the environment or .env overrides db_path, and so on.
    model_config = SettingsConfigDict(
        env_prefix="AXION_", env_file=REPO / ".env", extra="ignore"
    )

    db_path: Path = REPO / "data" / "axion.duckdb"
