"""Settings for the bot process, read from the environment or ``.env``."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class BotSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    bot_token: SecretStr = Field(
        ..., min_length=1, description="The bot token that @BotFather gives you."
    )
    database_path: Path = Field(
        default=Path("data/games.sqlite3"),
        description="Where the SQLite file with the lobbies and the game log is kept.",
    )
    guess_seconds: int = Field(
        default=60,
        ge=1,
        description="How many seconds guessers get to send their guess.",
    )
