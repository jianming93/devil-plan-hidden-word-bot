from enum import Enum


class GameStatus(Enum):
    GAME_SELECTING_SECRET_WORDS = "GAME_SELECTING_SECRET_WORDS"
    GAME_RANDOMIZING_PLAYER_ORDER = "GAME_RANDOMIZING_PLAYER_ORDER"
    GAME_PROMPTING = "GAME_PROMPTING"
    GAME_GUESSING = "GAME_GUESSING"
    GAME_SCORING = "GAME_SCORING_PLAYERS"
    GAME_FINALIZING = "GAME_FINALIZING"
    GAME_COMPLETED = "GAME_COMPLETED"
    GAME_CANCELLED = "GAME_CANCELLED"


class SimilarityMode(Enum):
    WORD2VEC = "WORD2VEC"


class SimilarityMetric(Enum):
    # Raw cosine similarity between the two word vectors, as Semantle shows it
    COSINE = "COSINE"
    # How high the word ranks among the secret word's nearest words
    RANK = "RANK"


class WordSource(Enum):
    WORDFREQ = "WORDFREQ"
    NLTK = "NLTK"
    HYBRID = "HYBRID"
