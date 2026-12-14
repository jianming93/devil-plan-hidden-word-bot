from pathlib import Path

import numpy as np
import pytest
from engine.enums import SimilarityMetric
from gensim.models import KeyedVectors
from inference.base import UnknownWordError
from inference.config import InferenceSettings
from inference.word2vec import (
    GOOGLE_NEWS_VECTORS,
    Word2VecModel,
    load_word2vec_model,
)

# A tiny vocabulary, listed from nearest to "tree" to furthest from it.
WORDS = {
    "tree": [1.0, 0.0, 0.0],
    "trees": [0.99, 0.01, 0.0],
    "Oak": [0.95, 0.05, 0.0],
    "rain_forest": [0.93, 0.07, 0.0],
    "forest": [0.9, 0.1, 0.0],
    "wood": [0.7, 0.3, 0.0],
    "car": [0.0, 0.0, 1.0],
}


def _vectors() -> KeyedVectors:
    vectors = KeyedVectors(vector_size=3)
    vectors.add_vectors(list(WORDS), np.array(list(WORDS.values()), dtype=np.float32))
    return vectors


def _model() -> Word2VecModel:
    return Word2VecModel(_vectors())


def _cosine(first: str, second: str) -> float:
    a, b = np.array(WORDS[first]), np.array(WORDS[second])
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_cosine_score_is_the_cosine_of_the_two_word_vectors() -> None:
    model = _model()

    score = model.compute_similarity_score("forest", "tree", SimilarityMetric.COSINE)
    unrelated = model.compute_similarity_score("car", "tree", SimilarityMetric.COSINE)

    assert score == pytest.approx(_cosine("forest", "tree"))
    assert unrelated == pytest.approx(0.0)


@pytest.mark.parametrize("metric", list(SimilarityMetric))
def test_the_secret_word_itself_scores_exactly_one(metric: SimilarityMetric) -> None:
    assert _model().compute_similarity_score("wood", "wood", metric) == 1.0


def test_rank_score_steps_down_from_the_nearest_word() -> None:
    model = _model()

    scores = [
        model.compute_similarity_score(word, "tree", SimilarityMetric.RANK)
        for word in ("trees", "forest", "wood")
    ]

    # "trees" is nearest. "forest" and "wood" are 4th and 5th of the 1000 ranks.
    assert scores == pytest.approx([1.0, 0.997, 0.996])


def test_rank_score_is_zero_outside_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("inference.word2vec.RANK_WINDOW", 4)
    model = _model()

    scores = [
        model.compute_similarity_score(word, "tree", SimilarityMetric.RANK)
        for word in ("trees", "forest", "wood", "car")
    ]

    assert scores == pytest.approx([1.0, 0.25, 0.0, 0.0])


@pytest.mark.parametrize("metric", list(SimilarityMetric))
def test_words_are_matched_ignoring_case_and_surrounding_spaces(
    metric: SimilarityMetric,
) -> None:
    model = _model()

    assert model.contains(" Forest ")
    assert model.compute_similarity_score(
        " Forest ", "TREE", metric
    ) == model.compute_similarity_score("forest", "tree", metric)


def test_contains_is_false_for_a_word_the_vectors_lack() -> None:
    assert not _model().contains("xyzzy")


@pytest.mark.parametrize(
    ("word", "secret_word"), [("xyzzy", "tree"), ("tree", "xyzzy")]
)
def test_scoring_a_word_the_vectors_lack_raises(word: str, secret_word: str) -> None:
    with pytest.raises(UnknownWordError, match="xyzzy"):
        _model().compute_similarity_score(word, secret_word, SimilarityMetric.COSINE)


def test_hint_is_the_nearest_plain_word_that_does_not_give_the_answer_away() -> None:
    # "trees" contains the secret word, "Oak" is capitalised and "rain_forest"
    # is a phrase, so the first usable word is "forest".
    assert _model().auto_select_word_hint("tree") == "forest"


def test_hint_skips_a_word_found_inside_the_secret_word() -> None:
    # "tree" is the nearest word to "trees", but it is most of the answer.
    assert _model().auto_select_word_hint("trees") == "forest"


def test_hint_skips_excluded_words() -> None:
    assert _model().auto_select_word_hint("tree", exclude=[" Forest "]) == "wood"


def test_hint_for_a_word_the_vectors_lack_raises() -> None:
    with pytest.raises(UnknownWordError):
        _model().auto_select_word_hint("xyzzy")


def test_hint_raises_when_no_usable_word_is_left() -> None:
    with pytest.raises(LookupError, match="No usable hint"):
        _model().auto_select_word_hint("tree", exclude=["forest", "wood", "car"])


def test_loader_reads_a_word2vec_file(tmp_path: Path) -> None:
    path = tmp_path / "vectors.bin"
    _vectors().save_word2vec_format(path, binary=True)

    model = load_word2vec_model(
        InferenceSettings(word2vec_path=path, word2vec_limit=None)
    )

    assert all(model.contains(word) for word in ("tree", "forest", "car"))
    assert model.compute_similarity_score(
        "forest", "tree", SimilarityMetric.COSINE
    ) == pytest.approx(_cosine("forest", "tree"))


def test_loader_keeps_only_the_first_words_up_to_the_limit(tmp_path: Path) -> None:
    path = tmp_path / "vectors.bin"
    _vectors().save_word2vec_format(path, binary=True)

    model = load_word2vec_model(InferenceSettings(word2vec_path=path, word2vec_limit=2))

    assert model.contains("trees")
    assert not model.contains("forest")


def test_loader_defaults_to_the_downloaded_google_news_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gensim.downloader.BASE_DIR", str(tmp_path))
    folder = tmp_path / GOOGLE_NEWS_VECTORS
    folder.mkdir()
    _vectors().save_word2vec_format(folder / f"{GOOGLE_NEWS_VECTORS}.gz", binary=True)

    model = load_word2vec_model(
        InferenceSettings(word2vec_path=None, word2vec_limit=None)
    )

    assert model.contains("wood")


def test_loader_says_how_to_get_the_vectors_when_the_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gensim.downloader.BASE_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError, match="make download-vectors"):
        load_word2vec_model(InferenceSettings(word2vec_path=None))


def test_settings_come_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORD2VEC_PATH", str(tmp_path / "vectors.bin"))
    monkeypatch.setenv("WORD2VEC_LIMIT", "")

    settings = InferenceSettings()

    assert settings.word2vec_path == tmp_path / "vectors.bin"
    assert settings.word2vec_limit is None


def test_settings_default_to_the_most_frequent_half_million_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WORD2VEC_PATH", raising=False)
    monkeypatch.delenv("WORD2VEC_LIMIT", raising=False)

    settings = InferenceSettings(_env_file=None)

    assert settings.word2vec_path is None
    assert settings.word2vec_limit == 500_000
