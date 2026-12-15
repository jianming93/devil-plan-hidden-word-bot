"""Plays whole games through the engine, the way the bot will drive it.

Nothing in the engine or the inference module is replaced with a fake here.
These are integration tests, so they are left out of the default test run and
of CI. The first test runs on a small vector file it writes itself; run it
with ``make integration-test``. The second is a trial run against the real
word vectors; run it with ``make trial-run``.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from engine.core import (
    finalizing_game,
    guessing_words,
    prompting_words,
    randomizing_player_order,
    scoring_players,
    select_secret_words,
    setup_game,
)
from engine.enums import GameStatus, SimilarityMetric, SimilarityMode, WordSource
from engine.models import GameSettings, GameState, PlayerRanking, SecretWordPlay
from gensim.models import KeyedVectors
from inference.base import UnknownWordError
from inference.factory import get_similarity_model

# Every test in this file is an integration test
pytestmark = pytest.mark.integration

PLAYER_IDS = ["p1", "p2", "p3", "p4"]

# How many guessers, taken in player order, get the secret word right on each
# guess attempt. There is one entry for each place in the prompting order:
# the 1st prompter's word is guessed by two players straight away, the 2nd's
# by one player on the second attempt, the 3rd's by nobody, and the 4th's by
# everyone.
CORRECT_GUESSERS = [[2], [0, 1], [0, 0, 0], [3]]
ATTEMPTS_PER_TURN = [len(attempts) for attempts in CORRECT_GUESSERS]
# What a guesser who misses writes down. It is not a word, so it can never be
# a secret word.
WRONG_GUESS = "not-the-word"

# The vocabulary of the built-in vector file. Words in the same group are
# close to each other, and words in different groups are unrelated.
GROUPS = [
    ["water", "river", "ocean", "lake"],
    ["music", "song", "band", "sound"],
    ["food", "meal", "bread", "rice"],
    ["house", "home", "room", "door"],
]
BUILT_IN_WORDS = {word for group in GROUPS for word in group}
UNKNOWN_WORD = "xyzzy"

# Words sent as prompts in the trial run that should be unrelated to any
# everyday secret word
FILLER_PROMPTS = [
    "xylophone",
    "giraffe",
    "volcano",
    "umbrella",
    "spaghetti",
    "telescope",
    "kangaroo",
    "harmonica",
    "cactus",
    "trombone",
    "igloo",
    "pajamas",
]

# Gives the prompts a prompter sends in one guess attempt, from their place in
# the prompting order (from 0), the attempt number (from 1), their secret
# word, and the prompts already shown for it.
PromptScript = Callable[[int, int, str, Sequence[str]], list[str]]


@dataclass
class GameLog:
    statuses: set[GameStatus] = field(default_factory=set)
    rejected_prompts: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


@pytest.fixture(autouse=True)
def fresh_model_cache() -> Iterator[None]:
    """Keep the vectors loaded for one game from being reused in another."""
    get_similarity_model.cache_clear()
    yield
    get_similarity_model.cache_clear()


def current_play(game: GameState) -> SecretWordPlay | None:
    """Return the current prompter's play this round, if they have prompted."""
    prompter = game.players[game.current_prompter_index]
    return next(
        (
            play
            for play in game.rounds[-1].plays
            if play.prompter_id == prompter.player_id
        ),
        None,
    )


def play_game(
    game: GameState, prompts_for: PromptScript, *, max_steps: int = 200
) -> GameLog:
    """Play ``game`` to the end by calling whatever its status asks for next."""
    log = GameLog()
    settings = game.game_settings
    model = get_similarity_model(settings.similarity_mode)
    for _ in range(max_steps):
        log.statuses.add(game.status)
        position = game.current_prompter_index
        prompter = game.players[position]
        match game.status:
            case GameStatus.GAME_SELECTING_SECRET_WORDS:
                log.lines.append(f"Round {game.current_round}")
                for player in list(game.players):
                    word = next(
                        word
                        for word in player.secret_words
                        if word not in player.used_secret_words
                    )
                    select_secret_words(game, player.player_id, word)
                    log.lines.append(
                        f"  {player.player_id} hides {word!r}, "
                        f"dealt {player.secret_words}"
                    )

            case GameStatus.GAME_RANDOMIZING_PLAYER_ORDER:
                randomizing_player_order(game)
                log.lines.append(
                    f"  Prompting order: {', '.join(game.rounds[-1].player_order)}"
                )

            case GameStatus.GAME_PROMPTING:
                play = current_play(game)
                secret_word = prompter.current_secret_word
                attempt_number = len(play.attempts) + 1 if play else 1
                shown = (
                    [word for attempt in play.attempts for word in attempt.prompts]
                    if play
                    else []
                )
                log.lines.append(
                    f"  {prompter.player_id} prompts for {secret_word!r}, "
                    f"attempt {attempt_number}"
                )
                accepted = 0
                for prompt in prompts_for(position, attempt_number, secret_word, shown):
                    try:
                        prompting_words(game, prompter.player_id, prompt)
                    except UnknownWordError:
                        log.rejected_prompts.append(prompt)
                        log.lines.append(f"    {prompt!r} rejected, not a known word")
                        continue
                    accepted += 1
                    cosine = model.compute_similarity_score(
                        prompt, secret_word, SimilarityMetric.COSINE
                    )
                    rank = model.compute_similarity_score(
                        prompt, secret_word, SimilarityMetric.RANK
                    )
                    log.lines.append(
                        f"    {prompt!r} cosine {cosine:.3f}, rank {rank:.3f}"
                    )
                    if game.status is not GameStatus.GAME_PROMPTING:
                        break
                else:
                    pytest.fail(
                        f"{prompter.player_id} ran out of prompts for "
                        f"{secret_word!r} while the game was still prompting"
                    )
                play = current_play(game)
                assert play is not None
                prompts = play.attempts[-1].prompts
                if len(prompts) > accepted:
                    cosine = model.compute_similarity_score(
                        prompts[-1], secret_word, SimilarityMetric.COSINE
                    )
                    log.lines.append(
                        f"    No prompt passed {settings.similarity_threshold}. "
                        f"Auto hint: {prompts[-1]!r} cosine {cosine:.3f}"
                    )
                else:
                    log.lines.append(
                        f"    {prompts[-1]!r} passed {settings.similarity_threshold}"
                    )

            case GameStatus.GAME_GUESSING:
                play = current_play(game)
                assert play is not None
                correct = CORRECT_GUESSERS[position][len(play.attempts) - 1]
                guessers = [
                    player.player_id
                    for player in game.players
                    if player.player_id != prompter.player_id
                ]
                for index, guesser in enumerate(guessers):
                    word = play.secret_word if index < correct else WRONG_GUESS
                    guessing_words(game, guesser, word)
                    log.lines.append(f"    {guesser} guesses {word!r}")

            case GameStatus.GAME_SCORING:
                play = current_play(game)
                assert play is not None
                attempt = play.attempts[-1]
                scoring_players(game)
                log.lines.append(f"    Points: {attempt.points}")

            case GameStatus.GAME_FINALIZING:
                finalizing_game(game)

            case GameStatus.GAME_COMPLETED:
                log.lines.append("Final ranking")
                log.lines.extend(
                    f"  {ranking.rank}. {ranking.player_id} with {ranking.score}"
                    for ranking in game.rankings
                )
                return log

            case _:
                pytest.fail(f"The game stopped at {game.status.value}")
    pytest.fail(f"The game was still {game.status.value} after {max_steps} steps")


def built_in_vectors() -> KeyedVectors:
    """Build vectors for ``GROUPS``.

    Each group has its own direction, so groups are unrelated. Inside a group
    each word leans a different amount to one side, so every word has a clear
    nearest, second nearest and third nearest neighbour.
    """
    words: list[str] = []
    rows: list[list[float]] = []
    for group_index, group in enumerate(GROUPS):
        for word_index, word in enumerate(group):
            row = [0.0] * (2 * len(GROUPS))
            row[group_index] = 1.0
            row[len(GROUPS) + group_index] = 0.2 * word_index
            words.append(word)
            rows.append(row)
    vectors = KeyedVectors(vector_size=2 * len(GROUPS))
    vectors.add_vectors(words, np.array(rows, dtype=np.float32))
    return vectors


def scripted_prompts(
    position: int, attempt_number: int, secret_word: str, shown: Sequence[str]
) -> list[str]:
    """Return the prompts for the built-in game, by place in the prompting order."""
    group = next(group for group in GROUPS if secret_word in group)
    close = [word for word in group if word != secret_word]
    # One word from each other group, and different words on each attempt
    unrelated = [other[attempt_number] for other in GROUPS if other is not group]
    match position:
        case 0:
            # A miss, then a prompt that passes
            return [unrelated[0], close[0]]
        case 1:
            # A word the model does not know, then a prompt that passes
            return [UNKNOWN_WORD, close[attempt_number - 1]]
        case 2:
            # Only misses, so the game has to pick the hint itself
            return unrelated
        case _:
            return [close[0]]


def test_four_players_play_two_rounds_to_a_final_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vector_path = tmp_path / "vectors.bin"
    built_in_vectors().save_word2vec_format(vector_path, binary=True)
    monkeypatch.setenv("WORD2VEC_PATH", str(vector_path))
    monkeypatch.delenv("WORD2VEC_LIMIT", raising=False)
    # The shuffle is the only thing replaced. It reverses the players, so the
    # order is p4, p3, p2, p1 in round 1 and p1, p2, p3, p4 in round 2.
    monkeypatch.setattr("engine.core.random.shuffle", lambda items: items.reverse())
    settings = GameSettings(
        total_rounds=2,
        word_source=WordSource.WORDFREQ,
        seed=7,
        similarity_mode=SimilarityMode.WORD2VEC,
        max_prompt_count=3,
    )

    game = setup_game(settings, PLAYER_IDS)
    dealt = {player.player_id: list(player.secret_words) for player in game.players}
    log = play_game(game, scripted_prompts)
    print("\n".join(log.lines))

    # The game ran from the deal to the final ranking through every phase.
    assert game.status is GameStatus.GAME_COMPLETED
    assert log.statuses == set(GameStatus) - {GameStatus.GAME_CANCELLED}

    # Each player was dealt two words of their own from the built-in words,
    # and hid one in each round.
    all_dealt = [word for words in dealt.values() for word in words]
    assert list(dealt) == PLAYER_IDS
    assert all(len(words) == 2 for words in dealt.values())
    assert len(set(all_dealt)) == 8
    assert set(all_dealt) <= BUILT_IN_WORDS
    assert [record.round_number for record in game.rounds] == [1, 2]
    for round_index, record in enumerate(game.rounds):
        assert record.secret_words == {
            player_id: words[round_index] for player_id, words in dealt.items()
        }

    # Every player prompted once per round, in that round's shuffled order.
    assert [record.player_order for record in game.rounds] == [
        ["p4", "p3", "p2", "p1"],
        ["p1", "p2", "p3", "p4"],
    ]
    for record in game.rounds:
        assert [play.prompter_id for play in record.plays] == record.player_order
        assert [len(play.attempts) for play in record.plays] == ATTEMPTS_PER_TURN

    # The prompts were recorded as sent. The unknown word was never recorded,
    # and the 3rd prompter got a different hint from their word's group on
    # each attempt.
    assert log.rejected_prompts == [UNKNOWN_WORD] * 4
    for record in game.rounds:
        for position, play in enumerate(record.plays):
            assert play.secret_word == record.secret_words[play.prompter_id]
            sent = [
                [
                    word
                    for word in scripted_prompts(position, number, play.secret_word, [])
                    if word != UNKNOWN_WORD
                ]
                for number in range(1, len(play.attempts) + 1)
            ]
            recorded = [attempt.prompts for attempt in play.attempts]
            if position != 2:
                assert recorded == sent
                continue
            assert [prompts[:-1] for prompts in recorded] == sent
            group = next(group for group in GROUPS if play.secret_word in group)
            hints = [prompts[-1] for prompts in recorded]
            assert sorted(hints) == sorted(set(group) - {play.secret_word})

    # Round 1: p3 and p2 guess p4's word (1 each). p3 survives one attempt (1)
    # before p4 guesses it (1). Nobody guesses p2's word (1 + 2 + 3). Everyone
    # guesses p1's word (1 each). Round 2 runs in the opposite order with the
    # prompter's points doubled.
    assert {player.player_id: player.score for player in game.players} == {
        "p1": 2,
        "p2": 12,
        "p3": 17,
        "p4": 2,
    }
    assert game.rankings == [
        PlayerRanking(rank=1, player_id="p3", score=17),
        PlayerRanking(rank=2, player_id="p2", score=12),
        PlayerRanking(rank=3, player_id="p1", score=2),
        PlayerRanking(rank=3, player_id="p4", score=2),
    ]

    # What each player did can be read back round by round.
    for player in game.players:
        history = game.player_history(player.player_id)
        assert [entry.secret_word for entry in history] == dealt[player.player_id]
        assert [entry.order_position for entry in history] == [
            record.player_order.index(player.player_id) + 1 for record in game.rounds
        ]
        assert sum(entry.points for entry in history) == player.score


@pytest.mark.real_vectors
def test_trial_run_with_the_real_word_vectors() -> None:
    started = time.perf_counter()
    try:
        model = get_similarity_model(SimilarityMode.WORD2VEC)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    load_seconds = time.perf_counter() - started

    def closest_word_prompts(
        position: int, attempt_number: int, secret_word: str, shown: Sequence[str]
    ) -> list[str]:
        """Send one unrelated word, then the closest word not shown yet.

        More unrelated words follow in case the closest word does not pass
        the threshold. The prompter then runs out of prompts and the game
        picks the hint. The 3rd prompter only sends unrelated words, so the
        game always picks their hint.
        """
        if position == 2:
            return FILLER_PROMPTS
        closest = model.auto_select_word_hint(secret_word, exclude=shown)
        return [FILLER_PROMPTS[0], closest, *FILLER_PROMPTS[1:]]

    settings = GameSettings(
        total_rounds=2, seed=2026, similarity_mode=SimilarityMode.WORD2VEC
    )
    started = time.perf_counter()
    game = setup_game(settings, PLAYER_IDS)
    setup_seconds = time.perf_counter() - started
    started = time.perf_counter()
    log = play_game(game, closest_word_prompts)
    play_seconds = time.perf_counter() - started

    print()
    print(f"Loaded the word vectors in {load_seconds:.1f}s")
    print(f"Dealt the secret words in {setup_seconds:.1f}s")
    print(f"Played the game in {play_seconds:.1f}s")
    print(
        f"Scoring by {settings.similarity_metric.value} "
        f"with threshold {settings.similarity_threshold}"
    )
    print("\n".join(log.lines))

    assert game.status is GameStatus.GAME_COMPLETED
    assert log.statuses == set(GameStatus) - {GameStatus.GAME_CANCELLED}
    for record in game.rounds:
        assert sorted(record.player_order) == PLAYER_IDS
        assert [play.prompter_id for play in record.plays] == record.player_order
        assert [len(play.attempts) for play in record.plays] == ATTEMPTS_PER_TURN
    for player in game.players:
        history = game.player_history(player.player_id)
        assert sum(entry.points for entry in history) == player.score
    assert [ranking.score for ranking in game.rankings] == sorted(
        (player.score for player in game.players), reverse=True
    )
