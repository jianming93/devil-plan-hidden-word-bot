"""Build and sample the word pools used by the game."""

import random
from collections.abc import Collection, Iterable, Iterator, Sequence
from itertools import islice

import nltk
from wordfreq import iter_wordlist

from engine.enums import WordSource
from engine.models import GameSettings


def generate_word_pool(
    settings: GameSettings,
    *,
    min_length: int = 4,
) -> list[str]:
    """Return the shared candidate pool described by ``settings``.

    The pool size is ``settings.word_pool_size``, which is independent of the
    round count except that settings require it to be at least ``total_rounds``.
    Only words that are mainly nouns are kept, so a secret word is something
    players can picture. Wordfreq and hybrid pools hold the most frequent of
    those words, in frequency order. Hybrid also drops stopwords. The NLTK pool
    is a random sample of the noun words in the words corpus, and
    ``settings.seed`` makes that sample repeatable. ``setup_game`` deals from
    this pool afterwards. Prompt words are not drawn from this pool.
    """
    count = settings.word_pool_size
    match settings.word_source:
        case WordSource.WORDFREQ:
            ranked = _nouns(clean_words(iter_wordlist("en"), min_length=min_length))
            pool = list(islice(ranked, count))
        case WordSource.HYBRID:
            ranked = _nouns(
                clean_words(
                    iter_wordlist("en"), min_length=min_length, stop_words=_stop_words()
                )
            )
            pool = list(islice(ranked, count))
        case WordSource.NLTK:
            dictionary = list(
                _nouns(
                    clean_words(
                        _nltk_words(), min_length=min_length, stop_words=_stop_words()
                    )
                )
            )
            pool = random.Random(settings.seed).sample(
                dictionary, min(count, len(dictionary))
            )
    if len(pool) < settings.total_rounds:
        raise ValueError(
            "The word pool must cover every round. "
            f"Got {len(pool)} words for {settings.total_rounds} rounds."
        )
    return pool


def clean_words(
    words: Iterable[str],
    *,
    min_length: int = 4,
    stop_words: Collection[str] = frozenset(),
) -> Iterator[str]:
    """Yield each usable word once, lowercased, in the order given.

    A word is usable when it is alphabetic, at least ``min_length`` letters
    long, and not a stopword.
    """
    seen: set[str] = set()
    for word in words:
        lowered = word.lower()
        if lowered in seen or lowered in stop_words:
            continue
        if lowered.isalpha() and len(lowered) >= min_length:
            seen.add(lowered)
            yield lowered


def _nouns(words: Iterable[str]) -> Iterator[str]:
    """Yield the words that are mainly nouns."""
    for word in words:
        if is_mainly_noun(word):
            yield word


def is_mainly_noun(word: str) -> bool:
    """Return whether ``word`` is used mainly as a noun.

    The exact spelling has to be a WordNet noun lemma, so an inflected form
    such as ``goes`` is rejected even though WordNet can turn it into ``go``.
    When WordNet has sense counts, the noun senses must be at least as common
    as the other senses. With no counts, every exact sense must be a noun.
    """
    _ensure_corpus("wordnet")
    noun_count = 0
    other_count = 0
    exact_noun = False
    exact_other = False
    for synset in nltk.corpus.wordnet.synsets(word):
        matched = False
        for lemma in synset.lemmas():
            if lemma.name().lower() != word:
                continue
            matched = True
            if synset.pos() == "n":
                noun_count += lemma.count()
            else:
                other_count += lemma.count()
        if not matched:
            continue
        if synset.pos() == "n":
            exact_noun = True
        else:
            exact_other = True
    if not exact_noun:
        return False
    if noun_count + other_count == 0:
        return not exact_other
    return noun_count >= other_count


def sample_words(
    pool: Sequence[str],
    count: int,
    *,
    rng: random.Random | None = None,
) -> list[str]:
    """Draw ``count`` words from ``pool`` without replacement."""
    if count < 0:
        raise ValueError("count must be at least 0")
    if count > len(pool):
        raise ValueError(f"Need {count} words, but the pool only has {len(pool)}")
    generator = rng if rng is not None else random.Random()
    return generator.sample(list(pool), count)


def _nltk_words() -> list[str]:
    _ensure_corpus("words")
    return list(nltk.corpus.words.words())


def _stop_words(language: str = "english") -> frozenset[str]:
    _ensure_corpus("stopwords")
    return frozenset(nltk.corpus.stopwords.words(language))


def _ensure_corpus(name: str) -> None:
    """Download an NLTK corpus only when it is not already installed."""
    try:
        nltk.data.find(f"corpora/{name}")
    except LookupError:
        nltk.download(name, quiet=True)
