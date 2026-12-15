from collections.abc import Iterator

import pytest
from engine.enums import SimilarityMode
from inference.factory import get_similarity_model


@pytest.fixture(autouse=True)
def fresh_model_cache() -> Iterator[None]:
    """Keep a model loaded in one test from being reused in another."""
    get_similarity_model.cache_clear()
    yield
    get_similarity_model.cache_clear()


def test_word2vec_mode_loads_the_word2vec_model_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[object] = []

    def fake_loader() -> object:
        loaded.append(object())
        return loaded[-1]

    monkeypatch.setattr("inference.word2vec.load_word2vec_model", fake_loader)

    first = get_similarity_model(SimilarityMode.WORD2VEC)
    second = get_similarity_model(SimilarityMode.WORD2VEC)

    assert first is second
    assert loaded == [first]
