from collections.abc import AsyncGenerator, Callable
from pathlib import Path

import pytest
from db.repository import Repository
from engine.models import GameSettings, PlayerState
from tests.bot_fakes import WORD_POOL, FixedSimilarityModel


@pytest.fixture
def player() -> Callable[..., PlayerState]:
    def build(
        player_id: str = "player-1",
        secret_words: list[str] | None = None,
    ) -> PlayerState:
        words = ["alpha"] if secret_words is None else secret_words
        return PlayerState(
            player_id=player_id,
            secret_words=words,
            used_secret_words=set(),
            current_secret_word=words[0] if words else "",
            score=0,
        )

    return build


@pytest.fixture
def fixed_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the engine a fixed word pool, fixed similarity scores and no shuffle.

    Without the shuffle, the players prompt in the order they joined.
    """
    model = FixedSimilarityModel()

    def word_pool(settings: GameSettings) -> list[str]:
        return list(WORD_POOL)

    monkeypatch.setattr("engine.core.get_similarity_model", lambda mode: model)
    monkeypatch.setattr("engine.core.generate_word_pool", word_pool)
    monkeypatch.setattr("engine.core.random.shuffle", lambda items: None)


@pytest.fixture
async def repository(tmp_path: Path) -> AsyncGenerator[Repository]:
    """Open a database of its own for each test."""
    repository = await Repository.open(tmp_path / "data" / "games.sqlite3")
    yield repository
    await repository.close()
