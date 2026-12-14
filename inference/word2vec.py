"""Word similarity from word2vec vectors, the way Semantle does it."""

from collections.abc import Collection
from pathlib import Path

import gensim.downloader
from engine.enums import SimilarityMetric
from gensim.models import KeyedVectors

from inference.base import UnknownWordError
from inference.config import InferenceSettings

# The vector set gensim downloads when no file path is configured
GOOGLE_NEWS_VECTORS = "word2vec-google-news-300"
# Rank scores cover this many of the secret word's nearest words. Anything
# further away scores 0.
RANK_WINDOW = 1000
# How many of the secret word's nearest words are searched for a usable hint
HINT_SEARCH_SIZE = 1000


class Word2VecModel:
    """Scores words and picks hints from one set of word vectors."""

    def __init__(self, vectors: KeyedVectors) -> None:
        self.vectors = vectors

    def contains(self, word: str) -> bool:
        return word.strip().lower() in self.vectors

    def known_word(self, word: str) -> str:
        """Return ``word`` as the vectors store it, or raise if they lack it."""
        cleaned = word.strip().lower()
        if cleaned not in self.vectors:
            raise UnknownWordError(f"{word!r} is not a word the model knows")
        return cleaned

    def compute_similarity_score(
        self, word: str, secret_word: str, metric: SimilarityMetric
    ) -> float:
        word = self.known_word(word)
        secret_word = self.known_word(secret_word)
        if word == secret_word:
            return 1.0
        match metric:
            case SimilarityMetric.COSINE:
                # Rounding can push near-identical vectors just past 1.0
                return min(1.0, float(self.vectors.similarity(word, secret_word)))
            case SimilarityMetric.RANK:
                # Rank 1 is the secret word's nearest word and scores 1.0. Each
                # rank after that scores a little less, down to 0.
                rank = self.vectors.rank(secret_word, word)
                return max(0.0, 1 - (rank - 1) / RANK_WINDOW)

    def auto_select_word_hint(
        self, secret_word: str, exclude: Collection[str] = ()
    ) -> str:
        secret_word = self.known_word(secret_word)
        excluded = {word.strip().lower() for word in exclude}
        nearest = self.vectors.most_similar(secret_word, topn=HINT_SEARCH_SIZE)
        for candidate, _ in nearest:
            # The vectors also hold phrases, names and numbers, which make poor hints
            if not (candidate.isalpha() and candidate.islower()):
                continue
            # A word inside the secret word, or built from it, gives the answer away
            if candidate in secret_word or secret_word in candidate:
                continue
            if candidate in excluded:
                continue
            return candidate
        raise LookupError(f"No usable hint was found for {secret_word!r}")


def load_word2vec_model(settings: InferenceSettings | None = None) -> Word2VecModel:
    """Load the word vectors from disk and wrap them in a ``Word2VecModel``.

    The file is the one in ``settings.word2vec_path``, or the GoogleNews
    vectors in gensim's download folder when no path is set.
    """
    settings = settings or InferenceSettings()
    path = settings.word2vec_path or (
        Path(gensim.downloader.BASE_DIR)
        / GOOGLE_NEWS_VECTORS
        / f"{GOOGLE_NEWS_VECTORS}.gz"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"No word vectors at {path}. Run `make download-vectors`, "
            "or set WORD2VEC_PATH to a binary word2vec-format file."
        )
    vectors = KeyedVectors.load_word2vec_format(
        path, binary=True, limit=settings.word2vec_limit
    )
    return Word2VecModel(vectors)
