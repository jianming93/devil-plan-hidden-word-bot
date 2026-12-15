from collections.abc import Collection, Sequence
from typing import Any

import pytest
from engine.core import (
    cancel_game,
    finalizing_game,
    guessing_words,
    prompting_words,
    randomizing_player_order,
    scoring_players,
    select_secret_words,
)
from engine.enums import GameStatus, SimilarityMetric, SimilarityMode
from engine.models import (
    GameSettings,
    GameState,
    GuessMade,
    PlayerRanking,
    PlayerRoundHistory,
    PlayerState,
)
from inference.base import UnknownWordError


def _player(
    player_id: str,
    secret_words: list[str],
    *,
    used_secret_words: set[str] | None = None,
    current_secret_word: str = "",
) -> PlayerState:
    return PlayerState(
        player_id=player_id,
        secret_words=secret_words,
        used_secret_words=used_secret_words or set(),
        current_secret_word=current_secret_word,
        score=0,
    )


def _game(
    players: list[PlayerState],
    *,
    status: GameStatus = GameStatus.GAME_SELECTING_SECRET_WORDS,
    total_rounds: int = 1,
    **settings: Any,
) -> GameState:
    return GameState(
        game_settings=GameSettings(
            total_rounds=total_rounds,
            similarity_mode=SimilarityMode.WORD2VEC,
            **settings,
        ),
        status=status,
        total_rounds=total_rounds,
        players=players,
        current_prompter_index=0,
    )


def _use_reversing_shuffle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the shuffle reverse the players, so each round's order is known."""
    monkeypatch.setattr("engine.core.random.shuffle", lambda items: items.reverse())


class _FakeSimilarityModel:
    """Stands in for the word vectors, with fixed scores and a fixed list of hints."""

    def __init__(self, scores: dict[str, float], hints: Sequence[str]) -> None:
        self.scores = scores
        self.hints = hints
        self.metrics_seen: list[SimilarityMetric] = []

    def contains(self, word: str) -> bool:
        return word in self.scores

    def compute_similarity_score(
        self, word: str, secret_word: str, metric: SimilarityMetric
    ) -> float:
        self.metrics_seen.append(metric)
        if word not in self.scores:
            raise UnknownWordError(f"{word!r} is not a word the model knows")
        return self.scores[word]

    def auto_select_word_hint(
        self, secret_word: str, exclude: Collection[str] = ()
    ) -> str:
        return next(hint for hint in self.hints if hint not in exclude)


def _use_similarity(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[str, float],
    *,
    hints: Sequence[str] = ("hint",),
) -> _FakeSimilarityModel:
    """Make the engine score prompts and pick hints with a fake model."""
    model = _FakeSimilarityModel(scores, hints)
    monkeypatch.setattr("engine.core.get_similarity_model", lambda mode: model)
    return model


def test_player_selects_one_secret_word_from_their_own_list() -> None:
    game = _game(
        [
            _player("p1", ["alpha", "bravo"]),
            _player("p2", ["charlie"]),
        ]
    )

    selected = select_secret_words(game, "p1", "bravo")
    first, second = selected.players

    assert selected is game
    assert first.current_secret_word == "bravo"
    assert first.secret_words == ["alpha", "bravo"]
    assert first.used_secret_words == set()
    assert second.current_secret_word == ""
    assert selected.status is GameStatus.GAME_SELECTING_SECRET_WORDS


def test_game_moves_on_once_every_player_has_chosen() -> None:
    game = _game(
        [
            _player("p1", ["alpha"]),
            _player("p2", ["bravo"]),
        ]
    )

    choosing = select_secret_words(game, "p1", "alpha")

    assert choosing is game
    assert choosing.status is GameStatus.GAME_SELECTING_SECRET_WORDS

    ready = select_secret_words(choosing, "p2", "bravo")
    assert [player.current_secret_word for player in ready.players] == [
        "alpha",
        "bravo",
    ]
    assert ready.status is GameStatus.GAME_RANDOMIZING_PLAYER_ORDER


def test_selection_rejects_a_word_outside_that_players_list() -> None:
    game = _game(
        [
            _player("p1", ["alpha"]),
            _player("p2", ["bravo"]),
        ]
    )

    with pytest.raises(ValueError, match="not one of p1's secret words"):
        select_secret_words(game, "p1", "bravo")


def test_selection_rejects_an_unknown_player() -> None:
    game = _game([_player("p1", ["alpha"])])

    with pytest.raises(ValueError, match="Unknown player"):
        select_secret_words(game, "missing", "alpha")


def test_selection_rejects_a_second_choice() -> None:
    game = _game([_player("p1", ["alpha", "bravo"], current_secret_word="alpha")])

    with pytest.raises(ValueError, match="already selected"):
        select_secret_words(game, "p1", "bravo")


def test_selection_rejects_a_used_word() -> None:
    game = _game(
        [_player("p1", ["alpha", "bravo"], used_secret_words={"alpha"})],
    )

    with pytest.raises(ValueError, match="already used"):
        select_secret_words(game, "p1", "alpha")


def test_guess_is_stored_for_the_secret_word_and_player() -> None:
    game = _game(
        [
            _player("prompter", ["secret"], current_secret_word="secret"),
            _player("guesser", ["other"]),
            _player("other-guesser", ["third"]),
        ],
        status=GameStatus.GAME_GUESSING,
    )

    guessing_words(game, "guesser", "secret")

    record = game.rounds[0]
    play = record.plays[0]
    assert record.round_number == 1
    assert play.secret_word == "secret"
    assert play.prompter_id == "prompter"
    assert [(guess.player_id, guess.word) for guess in play.attempts[0].guesses] == [
        ("guesser", "secret"),
    ]
    assert game.status is GameStatus.GAME_GUESSING


def test_a_later_round_keeps_the_earlier_play() -> None:
    game = _game(
        [
            _player("prompter", ["secret", "next"], current_secret_word="secret"),
            _player("guesser", ["other", "another"]),
        ],
        status=GameStatus.GAME_GUESSING,
        total_rounds=2,
    )

    guessing_words(game, "guesser", "first-guess")
    game.status = GameStatus.GAME_GUESSING
    game.current_round = 2
    game.players[0].current_secret_word = "next"
    guessing_words(game, "guesser", "second-guess")

    assert [
        (
            record.round_number,
            record.plays[0].secret_word,
            record.plays[0].attempts[0].guesses[0].word,
        )
        for record in game.rounds
    ] == [(1, "secret", "first-guess"), (2, "next", "second-guess")]
    assert [len(record.plays) for record in game.rounds] == [1, 1]


def test_chosen_secret_word_is_recorded_for_the_round() -> None:
    game = _game(
        [
            _player("p1", ["alpha", "bravo"]),
            _player("p2", ["charlie"]),
        ]
    )

    select_secret_words(game, "p1", "bravo")

    assert [(record.round_number, record.secret_words) for record in game.rounds] == [
        (1, {"p1": "bravo"}),
    ]


def test_each_round_keeps_its_own_player_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_reversing_shuffle(monkeypatch)
    game = _game(
        [
            _player("p1", ["alpha", "delta"], current_secret_word="alpha"),
            _player("p2", ["bravo", "echo"], current_secret_word="bravo"),
            _player("p3", ["charlie", "foxtrot"], current_secret_word="charlie"),
        ],
        status=GameStatus.GAME_RANDOMIZING_PLAYER_ORDER,
        total_rounds=2,
    )

    randomizing_player_order(game)

    assert game.status is GameStatus.GAME_PROMPTING
    assert game.current_prompter_index == 0

    game.current_round = 2
    game.status = GameStatus.GAME_RANDOMIZING_PLAYER_ORDER
    randomizing_player_order(game)

    assert [(record.round_number, record.player_order) for record in game.rounds] == [
        (1, ["p3", "p2", "p1"]),
        (2, ["p1", "p2", "p3"]),
    ]


def test_player_order_is_only_shuffled_in_its_phase() -> None:
    game = _game([_player("p1", ["alpha"])], status=GameStatus.GAME_GUESSING)

    with pytest.raises(ValueError, match="GAME_RANDOMIZING_PLAYER_ORDER"):
        randomizing_player_order(game)


def _prompting_game(**settings: Any) -> GameState:
    return _game(
        [
            _player("prompter", ["secret", "spare"], current_secret_word="secret"),
            _player("guesser", ["other", "extra"], current_secret_word="other"),
        ],
        status=GameStatus.GAME_PROMPTING,
        **settings,
    )


def _play_attempt(game: GameState, guesses: dict[str, str]) -> None:
    """Play one guess attempt for the current prompter, then score it."""
    prompter = game.players[game.current_prompter_index]
    prompting_words(game, prompter.player_id, "warm")
    for player_id, word in guesses.items():
        guessing_words(game, player_id, word)
    scoring_players(game)


def test_prompts_are_recorded_until_one_is_similar_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"cold": 0.1, "warm": 0.99})
    game = _prompting_game()

    prompting_words(game, "prompter", "cold")

    assert game.status is GameStatus.GAME_PROMPTING

    prompting_words(game, "prompter", "warm")

    play = game.rounds[0].plays[0]
    assert (play.prompter_id, play.secret_word) == ("prompter", "secret")
    assert [attempt.prompts for attempt in play.attempts] == [["cold", "warm"]]
    assert game.status is GameStatus.GAME_GUESSING


def test_auto_selected_hint_is_recorded_after_the_last_allowed_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"cold": 0.1, "colder": 0.2}, hints=["classified"])
    game = _prompting_game(max_prompt_count=2)

    prompting_words(game, "prompter", "cold")
    prompting_words(game, "prompter", "colder")

    assert game.rounds[0].plays[0].attempts[0].prompts == [
        "cold",
        "colder",
        "classified",
    ]
    assert game.players[0].current_secret_word == "secret"
    assert game.status is GameStatus.GAME_GUESSING


def test_a_later_attempt_does_not_repeat_an_auto_selected_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(
        monkeypatch,
        {"cold": 0.1, "colder": 0.2},
        hints=["cold", "classified", "concealed"],
    )
    game = _prompting_game(max_prompt_count=1)

    prompting_words(game, "prompter", "cold")
    guessing_words(game, "guesser", "wrong")
    scoring_players(game)
    prompting_words(game, "prompter", "colder")

    # The prompter's own words and the first attempt's hint are all skipped.
    assert [attempt.prompts for attempt in game.rounds[0].plays[0].attempts] == [
        ["cold", "classified"],
        ["colder", "concealed"],
    ]


@pytest.mark.parametrize(
    ("settings", "expected_metric"),
    [
        ({}, SimilarityMetric.COSINE),
        ({"similarity_metric": SimilarityMetric.RANK}, SimilarityMetric.RANK),
    ],
)
def test_prompts_are_scored_with_the_metric_from_the_settings(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, Any],
    expected_metric: SimilarityMetric,
) -> None:
    model = _use_similarity(monkeypatch, {"warm": 0.99})
    game = _prompting_game(**settings)

    prompting_words(game, "prompter", "warm")

    assert model.metrics_seen == [expected_metric]


def test_prompting_uses_the_threshold_from_the_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.7})
    game = _prompting_game(similarity_threshold=0.8)

    prompting_words(game, "prompter", "warm")

    assert game.status is GameStatus.GAME_PROMPTING


def test_a_prompt_the_model_does_not_know_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.99})
    game = _prompting_game()

    with pytest.raises(UnknownWordError):
        prompting_words(game, "prompter", "xyzzy")

    assert game.rounds == []
    assert game.status is GameStatus.GAME_PROMPTING


def test_prompts_after_a_guessed_attempt_start_a_new_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.99, "hot": 0.99})
    game = _prompting_game()

    prompting_words(game, "prompter", "warm")
    guessing_words(game, "guesser", "wrong")

    assert game.status is GameStatus.GAME_SCORING

    game.status = GameStatus.GAME_PROMPTING
    prompting_words(game, "prompter", "hot")
    guessing_words(game, "guesser", "secret")

    attempts = game.rounds[0].plays[0].attempts
    assert [attempt.prompts for attempt in attempts] == [["warm"], ["hot"]]
    assert [
        [(guess.player_id, guess.word) for guess in attempt.guesses]
        for attempt in attempts
    ] == [[("guesser", "wrong")], [("guesser", "secret")]]


def test_only_the_current_prompter_can_prompt() -> None:
    game = _prompting_game()

    with pytest.raises(ValueError, match="not the current prompter"):
        prompting_words(game, "guesser", "warm")

    assert game.rounds == []


def test_prompting_rejects_the_wrong_phase() -> None:
    game = _prompting_game()
    game.status = GameStatus.GAME_GUESSING

    with pytest.raises(ValueError, match="GAME_PROMPTING"):
        prompting_words(game, "prompter", "warm")


def test_player_history_follows_a_player_through_reshuffled_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_reversing_shuffle(monkeypatch)
    _use_similarity(monkeypatch, {"warm": 0.99, "cold": 0.1, "hot": 0.99, "near": 0.99})
    game = _game(
        [
            _player("p1", ["alpha", "delta"]),
            _player("p2", ["bravo", "echo"]),
        ],
        total_rounds=2,
    )

    # Round 1: the shuffle puts p2 first.
    select_secret_words(game, "p1", "alpha")
    select_secret_words(game, "p2", "bravo")
    randomizing_player_order(game)
    prompting_words(game, "p2", "warm")
    guessing_words(game, "p1", "bravo")
    scoring_players(game)  # p1 got it, so p1 scores and prompts next
    prompting_words(game, "p1", "cold")
    prompting_words(game, "p1", "hot")
    guessing_words(game, "p2", "apple")
    scoring_players(game)  # p2 missed, so p1 scores and prompts again
    prompting_words(game, "p1", "warm")
    guessing_words(game, "p2", "alpha")
    scoring_players(game)  # p2 got it, which ends round 1

    # Round 2: the shuffle puts p1 first.
    select_secret_words(game, "p1", "delta")
    select_secret_words(game, "p2", "echo")
    randomizing_player_order(game)
    prompting_words(game, "p1", "near")
    guessing_words(game, "p2", "delta")
    scoring_players(game)  # p2 got it, so p2 scores and prompts next
    prompting_words(game, "p2", "warm")
    guessing_words(game, "p1", "nope")
    scoring_players(game)  # p1 missed, so p2 scores double in round 2

    assert game.player_history("p1") == [
        PlayerRoundHistory(
            round_number=1,
            order_position=2,
            secret_word="alpha",
            prompts=[["cold", "hot"], ["warm"]],
            guesses=[GuessMade(prompter_id="p2", attempt_number=1, word="bravo")],
            points=2,
        ),
        PlayerRoundHistory(
            round_number=2,
            order_position=1,
            secret_word="delta",
            prompts=[["near"]],
            guesses=[GuessMade(prompter_id="p2", attempt_number=1, word="nope")],
            points=0,
        ),
    ]
    assert game.player_history("p2") == [
        PlayerRoundHistory(
            round_number=1,
            order_position=1,
            secret_word="bravo",
            prompts=[["warm"]],
            guesses=[
                GuessMade(prompter_id="p1", attempt_number=1, word="apple"),
                GuessMade(prompter_id="p1", attempt_number=2, word="alpha"),
            ],
            points=1,
        ),
        PlayerRoundHistory(
            round_number=2,
            order_position=2,
            secret_word="echo",
            prompts=[["warm"]],
            guesses=[GuessMade(prompter_id="p1", attempt_number=1, word="delta")],
            points=3,
        ),
    ]
    assert {player.player_id: player.score for player in game.players} == {
        "p1": 2,
        "p2": 4,
    }


def test_each_correct_guesser_scores_the_round_points() -> None:
    game = _game(
        [
            _player("prompter", ["secret"], current_secret_word="secret"),
            _player("g1", ["one"]),
            _player("g2", ["two"]),
            _player("g3", ["three"]),
        ],
        status=GameStatus.GAME_GUESSING,
        guesser_points_per_round=[4],
    )
    guessing_words(game, "g1", "secret")
    guessing_words(game, "g2", "wrong")
    guessing_words(game, "g3", "secret")

    scoring_players(game)

    assert {player.player_id: player.score for player in game.players} == {
        "prompter": 0,
        "g1": 4,
        "g2": 0,
        "g3": 4,
    }
    assert game.rounds[0].plays[0].attempts[0].points == {"g1": 4, "g3": 4}
    # A correct guess ends the turn, even though attempts were left.
    assert (game.current_prompter_index, game.status) == (
        1,
        GameStatus.GAME_PROMPTING,
    )


@pytest.mark.parametrize(
    ("current_round", "expected_points"),
    [(1, [1, 2, 3]), (2, [2, 4, 6])],
)
def test_prompter_scores_for_each_attempt_every_guesser_misses(
    monkeypatch: pytest.MonkeyPatch,
    current_round: int,
    expected_points: list[int],
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.99})
    game = _prompting_game(total_rounds=2)
    game.current_round = current_round

    for _ in expected_points:
        # While attempts remain, the same prompter prompts again.
        assert (game.current_prompter_index, game.status) == (
            0,
            GameStatus.GAME_PROMPTING,
        )
        _play_attempt(game, {"guesser": "wrong"})

    attempts = game.rounds[0].plays[0].attempts
    assert [attempt.points for attempt in attempts] == [
        {"prompter": points} for points in expected_points
    ]
    assert [player.score for player in game.players] == [sum(expected_points), 0]
    # No attempts are left, so the next player prompts.
    assert (game.current_prompter_index, game.status) == (
        1,
        GameStatus.GAME_PROMPTING,
    )


def test_prompter_points_use_the_configured_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.99})
    game = _prompting_game(
        max_guess_attempts=2,
        prompter_points_per_attempt=[5, 1],
        prompter_round_multipliers=[3],
    )

    _play_attempt(game, {"guesser": "wrong"})
    _play_attempt(game, {"guesser": "wrong"})

    attempts = game.rounds[0].plays[0].attempts
    assert [attempt.points for attempt in attempts] == [
        {"prompter": 15},
        {"prompter": 3},
    ]
    assert game.players[0].score == 18


def test_a_guess_matches_ignoring_case_and_surrounding_spaces() -> None:
    game = _game(
        [
            _player("prompter", ["secret"], current_secret_word="secret"),
            _player("guesser", ["other"]),
        ],
        status=GameStatus.GAME_GUESSING,
    )
    guessing_words(game, "guesser", " Secret ")

    scoring_players(game)

    assert [player.score for player in game.players] == [0, 1]


def test_scoring_the_last_prompter_starts_the_next_round() -> None:
    game = _game(
        [
            _player("p1", ["alpha", "delta"], current_secret_word="alpha"),
            _player("p2", ["bravo", "echo"], current_secret_word="bravo"),
        ],
        status=GameStatus.GAME_GUESSING,
        total_rounds=2,
    )
    game.current_prompter_index = 1
    guessing_words(game, "p1", "bravo")

    scoring_players(game)

    assert game.status is GameStatus.GAME_SELECTING_SECRET_WORDS
    assert game.current_round == 2
    assert game.current_prompter_index == 0
    assert [
        (player.current_secret_word, player.used_secret_words)
        for player in game.players
    ] == [("", {"alpha"}), ("", {"bravo"})]


def test_scoring_the_last_prompter_of_the_last_round_moves_to_finalizing() -> None:
    game = _game(
        [
            _player("p1", ["alpha"], current_secret_word="alpha"),
            _player("p2", ["bravo"], current_secret_word="bravo"),
        ],
        status=GameStatus.GAME_GUESSING,
    )
    game.current_prompter_index = 1
    guessing_words(game, "p1", "bravo")

    scoring_players(game)

    assert game.status is GameStatus.GAME_FINALIZING
    assert game.current_round == 1


def test_scoring_rejects_the_wrong_phase() -> None:
    game = _game([_player("p1", ["alpha"])], status=GameStatus.GAME_GUESSING)

    with pytest.raises(ValueError, match="GAME_SCORING"):
        scoring_players(game)


def test_scoring_needs_a_guess_attempt() -> None:
    game = _game(
        [
            _player("prompter", ["secret"], current_secret_word="secret"),
            _player("guesser", ["other"]),
        ],
        status=GameStatus.GAME_SCORING,
    )

    with pytest.raises(ValueError, match="no guess attempt"):
        scoring_players(game)


def test_finalizing_ranks_players_by_score_and_completes_the_game() -> None:
    game = _game(
        [_player("p1", ["alpha"]), _player("p2", ["bravo"]), _player("p3", ["cat"])],
        status=GameStatus.GAME_FINALIZING,
    )
    for player, score in zip(game.players, [3, 9, 5], strict=True):
        player.score = score

    finalized = finalizing_game(game)

    assert finalized is game
    assert game.rankings == [
        PlayerRanking(rank=1, player_id="p2", score=9),
        PlayerRanking(rank=2, player_id="p3", score=5),
        PlayerRanking(rank=3, player_id="p1", score=3),
    ]
    assert game.status is GameStatus.GAME_COMPLETED


def test_tied_players_share_a_rank_and_the_next_rank_is_skipped() -> None:
    game = _game(
        [
            _player("p4", ["dog"]),
            _player("p3", ["cat"]),
            _player("p2", ["bravo"]),
            _player("p1", ["alpha"]),
        ],
        status=GameStatus.GAME_FINALIZING,
    )
    for player, score in zip(game.players, [5, 10, 5, 10], strict=True):
        player.score = score

    finalizing_game(game)

    # Tied players are listed by player ID, not by their place in the order.
    assert game.rankings == [
        PlayerRanking(rank=1, player_id="p1", score=10),
        PlayerRanking(rank=1, player_id="p3", score=10),
        PlayerRanking(rank=3, player_id="p2", score=5),
        PlayerRanking(rank=3, player_id="p4", score=5),
    ]


def test_finalizing_rejects_the_wrong_phase() -> None:
    game = _game([_player("p1", ["alpha"])], status=GameStatus.GAME_SCORING)

    with pytest.raises(ValueError, match="GAME_FINALIZING"):
        finalizing_game(game)

    assert game.rankings == []


def test_a_game_played_to_the_end_ranks_players_by_what_they_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.99})
    game = _game(
        [
            _player("p1", ["alpha"], current_secret_word="alpha"),
            _player("p2", ["bravo"], current_secret_word="bravo"),
        ],
        status=GameStatus.GAME_PROMPTING,
    )

    # p2 gets p1's word on the first attempt, then p1 misses p2's word 3 times.
    _play_attempt(game, {"p2": "alpha"})
    for _ in range(3):
        _play_attempt(game, {"p1": "wrong"})
    assert game.status is GameStatus.GAME_FINALIZING

    finalizing_game(game)

    assert game.rankings == [
        PlayerRanking(rank=1, player_id="p2", score=7),
        PlayerRanking(rank=2, player_id="p1", score=0),
    ]
    assert game.status is GameStatus.GAME_COMPLETED


@pytest.mark.parametrize(
    "status",
    [
        GameStatus.GAME_SELECTING_SECRET_WORDS,
        GameStatus.GAME_RANDOMIZING_PLAYER_ORDER,
        GameStatus.GAME_PROMPTING,
        GameStatus.GAME_GUESSING,
        GameStatus.GAME_SCORING,
        GameStatus.GAME_FINALIZING,
    ],
)
def test_a_game_in_progress_can_be_cancelled(status: GameStatus) -> None:
    game = _game([_player("p1", ["alpha"])], status=status)

    cancelled = cancel_game(game)

    assert cancelled is game
    assert game.status is GameStatus.GAME_CANCELLED


def test_cancelling_keeps_what_was_played_and_makes_no_rankings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_similarity(monkeypatch, {"warm": 0.99})
    game = _prompting_game()
    _play_attempt(game, {"guesser": "wrong"})
    rounds_before = game.model_copy(deep=True).rounds

    cancel_game(game)

    assert game.rounds == rounds_before
    assert [player.score for player in game.players] == [1, 0]
    assert game.players[0].current_secret_word == "secret"
    assert game.rankings == []


def test_a_cancelled_game_accepts_no_more_moves() -> None:
    game = _prompting_game()
    cancel_game(game)

    with pytest.raises(ValueError, match="GAME_PROMPTING"):
        prompting_words(game, "prompter", "warm")


@pytest.mark.parametrize(
    "status", [GameStatus.GAME_COMPLETED, GameStatus.GAME_CANCELLED]
)
def test_a_game_that_has_ended_cannot_be_cancelled(status: GameStatus) -> None:
    game = _game([_player("p1", ["alpha"])], status=status)

    with pytest.raises(ValueError, match=f"already ended with status {status.value}"):
        cancel_game(game)

    assert game.status is status


def test_a_player_cannot_guess_twice_in_one_attempt() -> None:
    game = _game(
        [
            _player("prompter", ["secret"], current_secret_word="secret"),
            _player("guesser", ["other"]),
            _player("other-guesser", ["third"]),
        ],
        status=GameStatus.GAME_GUESSING,
    )
    guessing_words(game, "guesser", "apple")

    with pytest.raises(ValueError, match="already guessed"):
        guessing_words(game, "guesser", "pear")


def test_prompter_cannot_score_as_a_guesser() -> None:
    game = _game(
        [
            _player("prompter", ["secret"], current_secret_word="secret"),
            _player("guesser", ["other"]),
        ],
        status=GameStatus.GAME_GUESSING,
    )

    with pytest.raises(ValueError, match="prompter"):
        guessing_words(game, "prompter", "secret")


def test_selection_rejects_the_wrong_phase() -> None:
    game = _game([_player("p1", ["alpha"])], status=GameStatus.GAME_GUESSING)

    with pytest.raises(ValueError, match="GAME_SELECTING_SECRET_WORDS"):
        select_secret_words(game, "p1", "alpha")
