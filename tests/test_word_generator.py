import random
from collections.abc import Collection
from types import SimpleNamespace

import pytest
from engine import word_generator
from engine.core import setup_game
from engine.enums import GameStatus, SimilarityMode, WordSource
from engine.models import GameSettings
from engine.word_generator import clean_words, generate_word_pool, sample_words

POOL = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]


def _settings(total_rounds: int = 2, seed: int | None = None) -> GameSettings:
    return GameSettings(
        total_rounds=total_rounds,
        similarity_mode=SimilarityMode.WORD2VEC,
        seed=seed,
    )


def _pool_settings(
    source: WordSource,
    word_pool_size: int,
    total_rounds: int = 1,
    seed: int | None = None,
) -> GameSettings:
    return GameSettings(
        total_rounds=total_rounds,
        word_source=source,
        word_pool_size=word_pool_size,
        similarity_mode=SimilarityMode.WORD2VEC,
        seed=seed,
    )


def _use_wordfreq(monkeypatch: pytest.MonkeyPatch, words: list[str]) -> None:
    monkeypatch.setattr(word_generator, "iter_wordlist", lambda language: iter(words))
    # These lists are about frequency and cleaning, not part of speech
    monkeypatch.setattr(word_generator, "is_mainly_noun", lambda word: True)


def _use_nltk(
    monkeypatch: pytest.MonkeyPatch,
    *,
    words: list[str] | None = None,
    stop_words: set[str] | None = None,
) -> None:
    monkeypatch.setattr(word_generator, "_nltk_words", lambda: words or [])
    monkeypatch.setattr(
        word_generator, "_stop_words", lambda: frozenset(stop_words or set())
    )
    monkeypatch.setattr(word_generator, "is_mainly_noun", lambda word: True)


def test_clean_words_keeps_usable_words_once_in_order() -> None:
    words = ["the", "Apple", "apple", "ok", "pear!", "quiet", "stone"]

    cleaned = list(clean_words(words, min_length=4, stop_words={"quiet"}))

    assert cleaned == ["apple", "stone"]


def test_wordfreq_returns_the_most_frequent_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_wordfreq(monkeypatch, ["the", "that", "apple", "banana", "cherry"])

    pool = generate_word_pool(_pool_settings(WordSource.WORDFREQ, 2))

    assert pool == ["that", "apple"]


def test_hybrid_also_drops_stopwords(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_wordfreq(monkeypatch, ["the", "that", "apple", "banana", "cherry"])
    _use_nltk(monkeypatch, stop_words={"that"})

    pool = generate_word_pool(_pool_settings(WordSource.HYBRID, 2))

    assert pool == ["apple", "banana"]


def test_nltk_samples_the_dictionary_repeatably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_nltk(
        monkeypatch,
        words=["Apple", "pear", "the", "that", "quiet", "stone"],
        stop_words={"that"},
    )

    settings = _pool_settings(WordSource.NLTK, 2, seed=1)
    first = generate_word_pool(settings)
    second = generate_word_pool(settings)

    assert first == second
    assert len(set(first)) == 2
    assert set(first) <= {"apple", "pear", "quiet", "stone"}


def test_nltk_returns_every_word_when_the_dictionary_is_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_nltk(monkeypatch, words=["apple", "pear"])

    pool = generate_word_pool(_pool_settings(WordSource.NLTK, 10))

    assert sorted(pool) == ["apple", "pear"]


def test_generate_word_pool_rejects_a_pool_shorter_than_the_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_nltk(monkeypatch, words=["apple"])

    with pytest.raises(ValueError):
        generate_word_pool(_pool_settings(WordSource.NLTK, 3, total_rounds=3))


def test_mainly_nouns_are_kept_and_other_words_are_rejected() -> None:
    assert word_generator.is_mainly_noun("apple")
    assert word_generator.is_mainly_noun("river")
    assert not word_generator.is_mainly_noun("goes")
    assert not word_generator.is_mainly_noun("good")
    assert not word_generator.is_mainly_noun("make")


def test_word_pool_keeps_only_mainly_nouns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        word_generator,
        "iter_wordlist",
        lambda language: iter(["goes", "good", "apple", "make", "river", "stone"]),
    )

    pool = generate_word_pool(_pool_settings(WordSource.WORDFREQ, 3))

    assert pool == ["apple", "river", "stone"]


def test_nltk_corpora_are_read_through_nltk(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Words:
        def words(self) -> list[str]:
            return ["Apple", "quiet"]

    class _Stopwords:
        def words(self, language: str) -> list[str]:
            return ["the"]

    class _Corpus:
        words = _Words()
        stopwords = _Stopwords()

    monkeypatch.setattr(word_generator, "_ensure_corpus", lambda name: None)
    monkeypatch.setattr(word_generator.nltk, "corpus", _Corpus())

    assert word_generator._nltk_words() == ["Apple", "quiet"]
    assert word_generator._stop_words() == frozenset({"the"})


def test_a_missing_corpus_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    downloaded: list[str] = []

    def missing(resource: str) -> None:
        raise LookupError(resource)

    monkeypatch.setattr(word_generator.nltk.data, "find", missing)
    monkeypatch.setattr(
        word_generator.nltk,
        "download",
        lambda name, quiet=False: downloaded.append(name),
    )

    word_generator._ensure_corpus("stopwords")

    assert downloaded == ["stopwords"]


def test_an_installed_corpus_is_not_downloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloaded: list[str] = []
    monkeypatch.setattr(word_generator.nltk.data, "find", lambda resource: resource)
    monkeypatch.setattr(
        word_generator.nltk,
        "download",
        lambda name, quiet=False: downloaded.append(name),
    )

    word_generator._ensure_corpus("stopwords")

    assert downloaded == []


def test_sample_words_draws_without_replacement() -> None:
    drawn = sample_words(POOL, 3, rng=random.Random(1))

    assert len(drawn) == 3
    assert len(set(drawn)) == 3
    assert set(drawn) <= set(POOL)


def test_sample_words_rejects_a_pool_that_is_too_small() -> None:
    with pytest.raises(ValueError):
        sample_words(["alpha"], 2)


def test_sample_words_rejects_a_negative_count() -> None:
    with pytest.raises(ValueError):
        sample_words(POOL, -1)


def _use_known_words(
    monkeypatch: pytest.MonkeyPatch, unknown: Collection[str] = ()
) -> None:
    """Give the engine a similarity model that knows every word but ``unknown``."""
    model = SimpleNamespace(contains=lambda word: word not in unknown)
    monkeypatch.setattr("engine.core.get_similarity_model", lambda mode: model)


def _use_pool(
    monkeypatch: pytest.MonkeyPatch,
    pool: list[str],
    unknown: Collection[str] = (),
) -> None:
    monkeypatch.setattr(
        "engine.core.generate_word_pool",
        lambda settings, **kwargs: list(pool),
    )
    _use_known_words(monkeypatch, unknown)


def test_setup_creates_the_word_pool_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(seed=4)
    seen: list[GameSettings] = []

    def fake_pool(received: GameSettings) -> list[str]:
        seen.append(received)
        return list(POOL)

    monkeypatch.setattr("engine.core.generate_word_pool", fake_pool)
    _use_known_words(monkeypatch)

    setup_game(settings, ["p1", "p2"])

    assert seen == [settings]


def test_setup_deals_each_player_their_own_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_pool(monkeypatch, POOL)
    game = setup_game(_settings(total_rounds=2), ["p1", "p2"])
    first, second = game.players

    assert len(first.secret_words) == 2
    assert len(second.secret_words) == 2
    assert set(first.secret_words).isdisjoint(second.secret_words)
    assert set(first.secret_words) | set(second.secret_words) <= set(POOL)
    assert first.current_secret_word == ""
    assert first.used_secret_words == set()
    assert first.score == 0
    assert game.status is GameStatus.GAME_SELECTING_SECRET_WORDS


def test_setup_deal_is_repeatable_with_a_seeded_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_pool(monkeypatch, POOL)
    settings = _settings(seed=7)
    first = setup_game(settings, ["p1", "p2"])
    second = setup_game(settings, ["p1", "p2"])

    assert [player.secret_words for player in first.players] == [
        player.secret_words for player in second.players
    ]


def test_setup_rejects_a_pool_that_cannot_cover_every_player(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_pool(monkeypatch, ["alpha", "bravo"])

    with pytest.raises(ValueError):
        setup_game(_settings(total_rounds=2), ["p1", "p2"])


def test_setup_never_deals_a_word_the_similarity_model_does_not_know(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_pool(monkeypatch, POOL, unknown={"alpha", "delta"})

    game = setup_game(_settings(total_rounds=2), ["p1", "p2"])

    dealt = {word for player in game.players for word in player.secret_words}
    assert dealt == {"bravo", "charlie", "echo", "foxtrot"}


def test_setup_rejects_a_pool_with_too_few_words_the_model_knows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_pool(monkeypatch, POOL, unknown={"alpha", "bravo", "charlie"})

    with pytest.raises(ValueError, match="pool only has 3"):
        setup_game(_settings(total_rounds=2), ["p1", "p2"])
