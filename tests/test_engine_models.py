from collections.abc import Callable

import pytest
from engine.enums import GameStatus, SimilarityMetric, SimilarityMode
from engine.models import (
    GameSettings,
    GameState,
    GuessAttempt,
    GuessMade,
    PlayerGuess,
    PlayerRanking,
    PlayerRoundHistory,
    PlayerState,
    RoundRecord,
    SecretWordPlay,
)
from pydantic import ValidationError


def _settings(total_rounds: int = 1) -> GameSettings:
    return GameSettings(
        total_rounds=total_rounds,
        similarity_mode=SimilarityMode.WORD2VEC,
    )


def test_game_state_assigns_a_uuid7(player: Callable[..., PlayerState]) -> None:
    game = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        players=[player()],
        current_prompter_index=0,
    )
    other = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        players=[player()],
        current_prompter_index=0,
    )

    assert game.game_id.version == 7
    assert game.game_id != other.game_id


def test_game_state_starts_at_round_one(player: Callable[..., PlayerState]) -> None:
    game = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        players=[player()],
        current_prompter_index=0,
    )

    assert game.current_round == 1
    assert game.total_rounds == 1


def test_game_state_starts_without_rankings(
    player: Callable[..., PlayerState],
) -> None:
    game = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        players=[player()],
        current_prompter_index=0,
    )

    assert game.rankings == []


def test_player_ranking_rejects_a_rank_below_one() -> None:
    with pytest.raises(ValidationError) as exc_info:
        PlayerRanking(rank=0, player_id="p1", score=3)

    assert any(error["loc"] == ("rank",) for error in exc_info.value.errors())


def test_game_state_rejects_round_below_one(player: Callable[..., PlayerState]) -> None:
    with pytest.raises(ValidationError) as exc_info:
        GameState(
            game_settings=_settings(),
            status=GameStatus.GAME_SELECTING_SECRET_WORDS,
            current_round=0,
            players=[player()],
            current_prompter_index=0,
        )

    assert any(error["loc"] == ("current_round",) for error in exc_info.value.errors())


def test_secret_words_must_cover_total_rounds(
    player: Callable[..., PlayerState],
) -> None:
    with pytest.raises(ValidationError):
        GameState(
            game_settings=_settings(total_rounds=2),
            status=GameStatus.GAME_SELECTING_SECRET_WORDS,
            total_rounds=2,
            players=[
                player(player_id="ready", secret_words=["alpha", "beta"]),
                player(player_id="short", secret_words=["alpha"]),
            ],
            current_prompter_index=0,
        )


def test_secret_words_may_match_total_rounds(
    player: Callable[..., PlayerState],
) -> None:
    game = GameState(
        game_settings=_settings(total_rounds=2),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        total_rounds=2,
        players=[player(secret_words=["alpha", "beta"])],
        current_prompter_index=0,
    )

    assert len(game.players[0].secret_words) == game.total_rounds


def test_game_starts_with_no_round_records(
    player: Callable[..., PlayerState],
) -> None:
    game = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        players=[player()],
        current_prompter_index=0,
    )

    assert game.rounds == []
    assert game.player_history("player-1") == []


def test_player_history_is_read_from_the_round_records(
    player: Callable[..., PlayerState],
) -> None:
    game = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_GUESSING,
        players=[player(player_id="p1"), player(player_id="p2")],
        current_prompter_index=0,
        rounds=[
            RoundRecord(
                round_number=1,
                secret_words={"p1": "alpha"},
                player_order=["p1", "p2"],
                plays=[
                    SecretWordPlay(
                        prompter_id="p1",
                        secret_word="alpha",
                        attempts=[
                            GuessAttempt(
                                prompts=["first", "letter"],
                                guesses=[PlayerGuess(player_id="p2", word="apple")],
                                points={"p1": 1},
                            ),
                            GuessAttempt(
                                prompts=["greek"],
                                guesses=[PlayerGuess(player_id="p2", word="alpha")],
                                points={"p2": 4},
                            ),
                        ],
                    )
                ],
            )
        ],
    )

    assert game.player_history("p1") == [
        PlayerRoundHistory(
            round_number=1,
            order_position=1,
            secret_word="alpha",
            prompts=[["first", "letter"], ["greek"]],
            guesses=[],
            points=1,
        )
    ]
    assert game.player_history("p2") == [
        PlayerRoundHistory(
            round_number=1,
            order_position=2,
            secret_word=None,
            prompts=[],
            guesses=[
                GuessMade(prompter_id="p1", attempt_number=1, word="apple"),
                GuessMade(prompter_id="p1", attempt_number=2, word="alpha"),
            ],
            points=4,
        )
    ]


def test_player_history_has_no_order_before_the_shuffle(
    player: Callable[..., PlayerState],
) -> None:
    game = GameState(
        game_settings=_settings(),
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        players=[player(player_id="p1")],
        current_prompter_index=0,
        rounds=[RoundRecord(round_number=1, secret_words={"p1": "alpha"})],
    )

    assert game.player_history("p1") == [
        PlayerRoundHistory(round_number=1, order_position=None, secret_word="alpha")
    ]


def test_guesser_points_default_to_one_per_round() -> None:
    settings = _settings(total_rounds=3)

    assert settings.guesser_points_per_round == [1, 1, 1]


def test_guesser_points_follow_the_given_round_values() -> None:
    settings = GameSettings(
        total_rounds=3,
        guesser_points_per_round=[5, 3, 1],
        similarity_mode=SimilarityMode.WORD2VEC,
    )

    assert settings.guesser_points_per_round == [5, 3, 1]


def test_guesser_points_must_cover_every_round() -> None:
    with pytest.raises(ValidationError):
        GameSettings(
            total_rounds=3,
            guesser_points_per_round=[5, 3],
            similarity_mode=SimilarityMode.WORD2VEC,
        )


def test_prompter_points_default_to_the_attempt_number_times_the_round() -> None:
    settings = GameSettings(
        total_rounds=2,
        max_guess_attempts=4,
        similarity_mode=SimilarityMode.WORD2VEC,
    )

    assert settings.prompter_points_per_attempt == [1, 2, 3, 4]
    assert settings.prompter_round_multipliers == [1, 2]


def test_prompter_points_follow_the_given_values() -> None:
    settings = GameSettings(
        total_rounds=2,
        max_guess_attempts=2,
        prompter_points_per_attempt=[5, 1],
        prompter_round_multipliers=[3, 10],
        similarity_mode=SimilarityMode.WORD2VEC,
    )

    assert settings.prompter_points_per_attempt == [5, 1]
    assert settings.prompter_round_multipliers == [3, 10]


def test_prompter_points_must_cover_every_guess_attempt() -> None:
    with pytest.raises(ValidationError, match="prompter_points_per_attempt"):
        GameSettings(
            max_guess_attempts=3,
            prompter_points_per_attempt=[1, 2],
            similarity_mode=SimilarityMode.WORD2VEC,
        )


def test_prompter_multipliers_must_cover_every_round() -> None:
    with pytest.raises(ValidationError, match="prompter_round_multipliers"):
        GameSettings(
            total_rounds=3,
            prompter_round_multipliers=[1, 2],
            similarity_mode=SimilarityMode.WORD2VEC,
        )


def test_max_guess_attempts_defaults_to_three() -> None:
    settings = _settings()

    assert settings.max_guess_attempts == 3


def test_word_pool_size_defaults_above_the_round_count() -> None:
    settings = _settings()

    assert settings.word_pool_size == 5000
    assert settings.word_pool_size >= settings.total_rounds


def test_word_pool_size_may_equal_total_rounds() -> None:
    settings = GameSettings(
        total_rounds=4,
        word_pool_size=4,
        similarity_mode=SimilarityMode.WORD2VEC,
    )

    assert settings.word_pool_size == settings.total_rounds


def test_word_pool_size_must_cover_total_rounds() -> None:
    with pytest.raises(ValidationError):
        GameSettings(
            total_rounds=4,
            word_pool_size=3,
            similarity_mode=SimilarityMode.WORD2VEC,
        )


def test_word_pool_size_must_be_at_least_one() -> None:
    with pytest.raises(ValidationError) as exc_info:
        GameSettings(
            word_pool_size=0,
            similarity_mode=SimilarityMode.WORD2VEC,
        )

    assert any(error["loc"] == ("word_pool_size",) for error in exc_info.value.errors())


def test_similarity_is_scored_by_cosine_unless_set() -> None:
    settings = GameSettings(similarity_mode=SimilarityMode.WORD2VEC)

    assert settings.similarity_metric is SimilarityMetric.COSINE
    assert settings.similarity_threshold == 0.40


@pytest.mark.parametrize("metric", [SimilarityMetric.RANK, "RANK"])
def test_rank_metric_has_its_own_default_threshold(
    metric: SimilarityMetric | str,
) -> None:
    settings = GameSettings.model_validate(
        {"similarity_mode": SimilarityMode.WORD2VEC, "similarity_metric": metric}
    )

    assert settings.similarity_metric is SimilarityMetric.RANK
    assert settings.similarity_threshold == 0.95


@pytest.mark.parametrize("metric", list(SimilarityMetric))
def test_a_given_similarity_threshold_is_kept(metric: SimilarityMetric) -> None:
    settings = GameSettings(
        similarity_mode=SimilarityMode.WORD2VEC,
        similarity_metric=metric,
        similarity_threshold=0.7,
    )

    assert settings.similarity_threshold == 0.7


def test_an_unknown_similarity_metric_is_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        GameSettings.model_validate(
            {"similarity_mode": SimilarityMode.WORD2VEC, "similarity_metric": "DICE"}
        )

    assert any(
        error["loc"] == ("similarity_metric",) for error in exc_info.value.errors()
    )


def test_game_state_requires_a_player() -> None:
    with pytest.raises(ValidationError):
        GameState(
            game_settings=_settings(),
            status=GameStatus.GAME_SELECTING_SECRET_WORDS,
            players=[],
            current_prompter_index=0,
        )
