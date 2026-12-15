"""The one place the rest of the game gets a similarity model from."""

from functools import cache

from engine.enums import SimilarityMode

from inference.base import SimilarityModel


@cache
def get_similarity_model(mode: SimilarityMode) -> SimilarityModel:
    """Return the similarity model for ``mode``, loading it on first use.

    The model is kept for the life of the process, because loading the word
    vectors is slow. Each approach is imported only when it is asked for, so
    its dependencies are not loaded until then.
    """
    match mode:
        case SimilarityMode.WORD2VEC:
            from inference.word2vec import load_word2vec_model

            return load_word2vec_model()
