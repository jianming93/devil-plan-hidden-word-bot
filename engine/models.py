"""Data models for the game engine.

This module contains the data models via pydantic for the game engine.
"""

from typing import Annotated, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator
from uuid6 import uuid7

from engine.enums import GameStatus, SimilarityMetric, SimilarityMode, WordSource

# The two metrics use different scales, so each has its own default threshold.
# 0.40 lets a fair cosine prompt such as river/stream open guessing. 0.50 was
# high enough that those prompts failed and the bot often had to give a hint.
DEFAULT_SIMILARITY_THRESHOLDS = {
    SimilarityMetric.COSINE: 0.40,
    SimilarityMetric.RANK: 0.95,
}


class PlayerState(BaseModel):
    player_id: str = Field(..., description="The player ID.")
    secret_words: list[str] = Field(
        ..., description="The secret words the player can select from."
    )
    used_secret_words: set[str] = Field(
        ..., description="The secret words the player has used before."
    )
    current_secret_word: str = Field(
        ..., description="The secret word the player is currently using."
    )
    score: int = Field(..., description="The score of the player.")


class PlayerGuess(BaseModel):
    player_id: str = Field(..., description="The player who submitted the guess.")
    word: str = Field(..., description="The word the player guessed.")


class GuessAttempt(BaseModel):
    prompts: list[str] = Field(
        default_factory=list,
        description="Prompt words given during this guess attempt.",
    )
    guesses: list[PlayerGuess] = Field(
        default_factory=list,
        description="Guesses submitted for this attempt, one per guesser.",
    )
    points: dict[str, int] = Field(
        default_factory=dict,
        description="Points paid for this attempt, keyed by player ID. Empty until it is scored.",
    )


class SecretWordPlay(BaseModel):
    prompter_id: str = Field(..., description="The player prompting this secret word.")
    secret_word: str = Field(..., description="The secret word being guessed.")
    attempts: list[GuessAttempt] = Field(
        default_factory=list,
        description="Guess attempts for this secret word. The last one is in progress.",
    )


class RoundRecord(BaseModel):
    round_number: int = Field(..., ge=1, description="The round this record is for.")
    secret_words: dict[str, str] = Field(
        default_factory=dict,
        description="The secret word each player chose this round, keyed by player ID.",
    )
    player_order: list[str] = Field(
        default_factory=list,
        description="Player IDs in prompting order after this round's shuffle.",
    )
    plays: list[SecretWordPlay] = Field(
        default_factory=list,
        description="Each prompter's secret word for this round, in the order played.",
    )


class GuessMade(BaseModel):
    prompter_id: str = Field(
        ..., description="The player whose secret word was guessed."
    )
    attempt_number: int = Field(
        ..., ge=1, description="Which guess attempt on that secret word, from 1."
    )
    word: str = Field(..., description="The word the player guessed.")


class PlayerRoundHistory(BaseModel):
    round_number: int = Field(..., ge=1, description="The round this history is for.")
    order_position: int | None = Field(
        default=None,
        description="The player's place in the prompting order, from 1. None before the shuffle.",
    )
    secret_word: str | None = Field(
        default=None,
        description="The secret word the player chose. None before they choose.",
    )
    prompts: list[list[str]] = Field(
        default_factory=list,
        description="Prompts the player gave as prompter, one list per guess attempt.",
    )
    guesses: list[GuessMade] = Field(
        default_factory=list,
        description="Guesses the player made on other players' secret words.",
    )
    points: int = Field(
        default=0,
        description="Points the player earned this round, as prompter and as guesser.",
    )


class PlayerRanking(BaseModel):
    rank: int = Field(
        ...,
        ge=1,
        description="The player's place, from 1. Players with the same score share a rank.",
    )
    player_id: str = Field(..., description="The player this ranking is for.")
    score: int = Field(..., description="The player's final score.")


class GameSettings(BaseModel):
    # Immutable settings for the game.
    model_config = ConfigDict(frozen=True)

    # General settings
    total_rounds: int = Field(
        default=1, ge=1, description="The total number of rounds in the game."
    )
    word_source: WordSource = Field(
        default=WordSource.HYBRID,
        description="Where the pool of secret words is generated from.",
    )
    word_pool_size: int = Field(
        default=5000,
        ge=1,
        description="How many candidate words the shared pool holds. Not derived from the round count.",
    )
    seed: int | None = Field(
        default=None,
        description="Seed for the word-pool sample and the secret-word deal. Leave unset for a fresh draw.",
    )
    # Prompter settings
    similarity_mode: SimilarityMode = Field(
        ..., description="The similarity mode for the game."
    )
    similarity_metric: SimilarityMetric = Field(
        default=SimilarityMetric.COSINE,
        description="How the similarity between a prompt and the secret word is scored.",
    )
    similarity_threshold: float = Field(
        default=DEFAULT_SIMILARITY_THRESHOLDS[SimilarityMetric.COSINE],
        ge=0.0,
        le=1.0,
        description="The score a prompt must pass to end the prompting. Defaults to 0.40 for cosine and 0.95 for rank.",
    )
    max_prompt_count: int = Field(
        default=10,
        ge=1,
        description="The maximum number of prompts allowed inside one guess attempt.",
    )
    max_guess_attempts: int = Field(
        default=3,
        ge=1,
        description="How many guess attempts are allowed for one secret word.",
    )
    prompter_points_per_attempt: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=list,
        description="Points the prompter earns when every guesser misses, for each guess attempt in order.",
    )
    prompter_round_multipliers: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=list,
        description="What the prompter's attempt points are multiplied by in each round, in round order.",
    )
    # Guesser settings
    guesser_points_per_round: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=list,
        description="Points awarded to a guesser for a correct guess in each round, in round order.",
    )
    duration_for_guessing: int = Field(
        default=10,
        ge=1,
        description="The duration for the guessing phase in seconds.",
    )

    @model_validator(mode="before")
    @classmethod
    def fill_default_points(cls, data: object) -> object:
        """Fill in the point values that were not given.

        Guessers get 1 point per round. The prompter gets 1, 2, 3, ... for each
        failed guess attempt, multiplied by the round number.
        """
        if not isinstance(data, dict):
            return data
        rounds = data.get("total_rounds", cls.model_fields["total_rounds"].default)
        if isinstance(rounds, int) and rounds >= 1:
            if not data.get("guesser_points_per_round"):
                data["guesser_points_per_round"] = [1] * rounds
            if not data.get("prompter_round_multipliers"):
                data["prompter_round_multipliers"] = list(range(1, rounds + 1))
        attempts = data.get(
            "max_guess_attempts", cls.model_fields["max_guess_attempts"].default
        )
        if (
            isinstance(attempts, int)
            and attempts >= 1
            and not data.get("prompter_points_per_attempt")
        ):
            data["prompter_points_per_attempt"] = list(range(1, attempts + 1))
        return data

    @model_validator(mode="before")
    @classmethod
    def fill_default_similarity_threshold(cls, data: object) -> object:
        """Use the threshold that suits the chosen metric when none was given."""
        if not isinstance(data, dict) or data.get("similarity_threshold") is not None:
            return data
        chosen = data.get("similarity_metric", SimilarityMetric.COSINE)
        for metric, threshold in DEFAULT_SIMILARITY_THRESHOLDS.items():
            # The metric may be given as the enum or as its value
            if chosen in (metric, metric.value):
                data["similarity_threshold"] = threshold
        return data

    @model_validator(mode="after")
    def word_pool_covers_total_rounds(self) -> Self:
        """The shared pool must be large enough to deal one word per round."""
        if self.word_pool_size < self.total_rounds:
            raise ValueError(
                "word_pool_size must be at least total_rounds "
                f"({self.word_pool_size} < {self.total_rounds})"
            )
        return self

    @model_validator(mode="after")
    def points_cover_rounds_and_attempts(self) -> Self:
        """Each round and each guess attempt has its own point value."""
        for name, values, count, unit in (
            (
                "guesser_points_per_round",
                self.guesser_points_per_round,
                self.total_rounds,
                "round",
            ),
            (
                "prompter_round_multipliers",
                self.prompter_round_multipliers,
                self.total_rounds,
                "round",
            ),
            (
                "prompter_points_per_attempt",
                self.prompter_points_per_attempt,
                self.max_guess_attempts,
                "guess attempt",
            ),
        ):
            if len(values) != count:
                raise ValueError(
                    f"{name} must have one value for each {unit} "
                    f"({len(values)} != {count})"
                )
        return self


class GameState(BaseModel):
    # Slightly defensive programming to ensure that the game state is always valid.
    model_config = ConfigDict(validate_assignment=True)

    game_id: UUID = Field(default_factory=uuid7, description="The unique game ID.")
    game_settings: GameSettings = Field(..., description="The settings of the game.")
    status: GameStatus = Field(..., description="The status of the game")
    current_round: int = Field(default=1, ge=1, description="The current round number.")
    total_rounds: int = Field(
        default=1, ge=1, description="The total number of rounds in the game."
    )
    players: list[PlayerState] = Field(
        ...,
        min_length=1,
        description="The players in the game. Need to have 2 players at least (minimum 1 prompter and 1 guesser).",
    )
    current_prompter_index: int = Field(
        ...,
        description="The index of the current prompter in the player order. The prompter is the player at the current index.",
    )
    rounds: list[RoundRecord] = Field(
        default_factory=list,
        description="Append-only record of each round. The last one is the round in progress.",
    )
    rankings: list[PlayerRanking] = Field(
        default_factory=list,
        description="Final standings, best first. Empty until the game is finalized.",
    )

    @model_validator(mode="after")
    def secret_words_cover_total_rounds(self) -> Self:
        """Each player needs at least one secret word per round."""
        short_players = [
            player.player_id
            for player in self.players
            if len(player.secret_words) < self.total_rounds
        ]
        if short_players:
            raise ValueError(
                "Each player needs at least as many secret words as total rounds. "
                f"Short by total_rounds={self.total_rounds}: {', '.join(short_players)}"
            )
        return self

    def player_history(self, player_id: str) -> list[PlayerRoundHistory]:
        """Return what one player did in each round, as prompter and as guesser.

        This is computed from ``rounds`` and is not stored.
        """
        history: list[PlayerRoundHistory] = []
        for record in self.rounds:
            prompts: list[list[str]] = []
            guesses: list[GuessMade] = []
            for play in record.plays:
                if play.prompter_id == player_id:
                    prompts.extend(list(attempt.prompts) for attempt in play.attempts)
                    continue
                for attempt_number, attempt in enumerate(play.attempts, start=1):
                    guesses.extend(
                        GuessMade(
                            prompter_id=play.prompter_id,
                            attempt_number=attempt_number,
                            word=guess.word,
                        )
                        for guess in attempt.guesses
                        if guess.player_id == player_id
                    )
            history.append(
                PlayerRoundHistory(
                    round_number=record.round_number,
                    order_position=(
                        record.player_order.index(player_id) + 1
                        if player_id in record.player_order
                        else None
                    ),
                    secret_word=record.secret_words.get(player_id),
                    prompts=prompts,
                    guesses=guesses,
                    points=sum(
                        attempt.points.get(player_id, 0)
                        for play in record.plays
                        for attempt in play.attempts
                    ),
                )
            )
        return history
