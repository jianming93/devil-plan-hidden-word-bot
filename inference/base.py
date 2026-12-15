"""The interface every similarity approach provides to the game engine."""

from collections.abc import Collection
from typing import Protocol

from engine.enums import SimilarityMetric


class UnknownWordError(ValueError):
    """The word is not in the model's vocabulary."""


class SimilarityModel(Protocol):
    """What the game engine needs from a similarity approach.

    Each approach (word2vec, GloVe, ...) loads its data in its own way and
    then answers these same calls.
    """

    def contains(self, word: str) -> bool:
        """Return whether the model can score ``word``."""
        ...

    def compute_similarity_score(
        self, word: str, secret_word: str, metric: SimilarityMetric
    ) -> float:
        """Return how similar ``word`` is to ``secret_word``, at most 1.0.

        Raises ``UnknownWordError`` when the model does not know either word.
        """
        ...

    def auto_select_word_hint(
        self, secret_word: str, exclude: Collection[str] = ()
    ) -> str:
        """Return the word most similar to ``secret_word`` that works as a hint.

        Words in ``exclude`` are skipped, so a hint already shown is not
        picked again. Raises ``UnknownWordError`` when the model does not know
        ``secret_word``.
        """
        ...
