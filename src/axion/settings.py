"""Project settings, read from environment variables or the .env file."""

from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO = Path(__file__).parents[2]


class Settings(BaseSettings):
    # AXION_DB_PATH in the environment or .env overrides db_path, and so on.
    model_config = SettingsConfigDict(
        env_prefix="AXION_", env_file=REPO / ".env", extra="ignore"
    )

    db_path: Path = REPO / "data" / "axion.duckdb"


class AlpacaSettings(BaseSettings):
    """Alpaca keys. SecretStr shows '**********' if printed, never the key."""

    model_config = SettingsConfigDict(env_file=REPO / ".env", extra="ignore")

    api_key: SecretStr = Field(validation_alias="ALPACA_API_KEY")
    secret_key: SecretStr = Field(validation_alias="ALPACA_SECRET_KEY")
    paper: bool = Field(validation_alias="ALPACA_PAPER")

    @field_validator("paper")
    @classmethod
    def paper_only(cls, paper: bool) -> bool:
        # CLAUDE.md rule 1: Axion never touches real money.
        if not paper:
            raise ValueError("ALPACA_PAPER must be true: Axion is paper-only")
        return paper


def load_alpaca_settings(env_file: Path | None = REPO / ".env") -> AlpacaSettings:
    """Load the Alpaca keys, or stop with a message naming what's wrong.

    Pydantic's own error message can include the values it was given, which
    here would be the keys, so we build our own from the variable names only.
    """
    try:
        return AlpacaSettings(_env_file=env_file)
    except ValidationError as error:
        problems = []
        for issue in error.errors():
            name = str(issue["loc"][0])
            if issue["type"] == "missing":
                problems.append(f"{name} is missing")
            elif name == "ALPACA_PAPER":
                problems.append("ALPACA_PAPER must be true")
            else:
                problems.append(f"{name} is invalid")
        raise SystemExit(
            "Alpaca settings problem: " + "; ".join(problems) + ". Check .env."
        ) from None
