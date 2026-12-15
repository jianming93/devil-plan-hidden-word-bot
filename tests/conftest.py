from collections.abc import Callable

import pytest
from engine.models import PlayerState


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
