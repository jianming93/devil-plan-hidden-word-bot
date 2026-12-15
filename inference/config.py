"""Settings for the inference module, read from the environment or ``.env``."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceSettings(BaseSettings):
    # An empty value in the environment means "not set"
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_parse_none_str=""
    )

    word2vec_path: Path | None = Field(
        default=None,
        description="Path to a binary word2vec-format file. Leave unset to use the GoogleNews vectors that gensim downloads.",
    )
    word2vec_limit: int | None = Field(
        default=500_000,
        ge=1,
        description="Load only this many of the most frequent words. Leave empty to load every word.",
    )
