"""Plays games through ``GameService`` on a real database.

The engine is the real one, with the fixed word pool and similarity scores of
the ``fixed_engine`` fixture. Without a shuffle, Alice prompts first, then Bob,
then Carol.
"""

import asyncio
from collections.abc import AsyncGenerator, Sequence

import pytest
from bot import messages
from bot.models import EventAction, Player, SessionState
from bot.service import MAX_ROUNDS, GameError, GameService, PrivateChatRequired
from db.repository import Repository
from engine import core
from engine.enums import GameStatus
from engine.models import GameState
from tests.bot_fakes import (
    CLOSE_PROMPT,
    FAR_PROMPT,
    GROUP_CHAT_ID,
    HINTS,
    UNKNOWN_PROMPT,
    FakeNotifier,
    TimerGate,
    running_guess_timers,
)

ALICE = Player(user_id=1, display_name="Alice")
BOB = Player(user_id=2, display_name="Bob")
CAROL = Player(user_id=3, display_name="Carol")
PLAYERS = [ALICE, BOB, CAROL]
GUESS_SECONDS = 45
WRONG_GUESS = "nope"

pytestmark = pytest.mark.usefixtures("fixed_engine")


@pytest.fixture
def notifier() -> FakeNotifier:
    return FakeNotifier()


@pytest.fixture
def gate() -> TimerGate:
    return TimerGate()


@pytest.fixture
async def service(
    repository: Repository, notifier: FakeNotifier, gate: TimerGate
) -> AsyncGenerator[GameService]:
    service = GameService(
        repository, notifier, guess_seconds=GUESS_SECONDS, sleep=gate.sleep
    )
    yield service
    await service.shutdown()


async def _start(
    service: GameService,
    rounds: int | None = None,
    players: Sequence[Player] = PLAYERS,
) -> None:
    """Open a lobby with the first player as host, let the rest join, and deal."""
    await service.new_game(GROUP_CHAT_ID, players[0], rounds)
    for player in players[1:]:
        await service.join(GROUP_CHAT_ID, player)
    await service.start_game(GROUP_CHAT_ID, players[0].user_id)


async def _pick(service: GameService, notifier: FakeNotifier, player: Player) -> str:
    """Tap the first button of the newest secret-word question the player got."""
    button = notifier.word_buttons(player.user_id)[0]
    return await service.select_secret_word(
        player.user_id, button.session_id, button.round_number, button.index
    )


async def _pick_all(
    service: GameService, notifier: FakeNotifier, players: Sequence[Player] = PLAYERS
) -> dict[int, str]:
    return {
        player.user_id: await _pick(service, notifier, player) for player in players
    }


async def _state(repository: Repository) -> GameState:
    """Return the live state of the group's newest game."""
    session = await repository.latest_game_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.game_id is not None
    state = await repository.latest_state(session.game_id)
    assert state is not None
    return state


async def _actions(repository: Repository, round_number: int) -> list[EventAction]:
    """Return the live actions logged in one round, in order."""
    state = await _state(repository)
    return [
        event.action
        for event in await repository.round_events(state.game_id, round_number)
        if not event.superseded
    ]


def _scores(state: GameState) -> dict[str, int]:
    return {player.player_id: player.score for player in state.players}


async def _everyone_guesses_right(
    service: GameService, prompter: Player, word: str
) -> None:
    """The prompter gives a prompt that passes, and every guesser gets the word."""
    await service.prompt(GROUP_CHAT_ID, prompter.user_id, CLOSE_PROMPT)
    for player in PLAYERS:
        if player != prompter:
            await service.guess(player.user_id, word)


# Lobby


async def test_new_game_opens_a_lobby_and_confirms_in_private(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await service.new_game(GROUP_CHAT_ID, ALICE, 3)

    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.state is SessionState.LOBBY
    assert session.host_user_id == ALICE.user_id
    assert session.players == [ALICE]
    assert session.settings.total_rounds == 3
    # The bot's guess time replaces the engine's default
    assert session.settings.duration_for_guessing == GUESS_SECONDS
    assert notifier.private_texts(ALICE.user_id) == [messages.JOINED_PRIVATE]
    assert notifier.group == [messages.lobby_opened(session)]
    assert "Alice opened a lobby for a game of 3 rounds" in notifier.group[0]


@pytest.mark.parametrize("rounds", [0, MAX_ROUNDS + 1])
async def test_new_game_turns_down_a_round_count_out_of_range(
    service: GameService, repository: Repository, rounds: int
) -> None:
    with pytest.raises(GameError, match=f"from 1 to {MAX_ROUNDS}"):
        await service.new_game(GROUP_CHAT_ID, ALICE, rounds)

    assert await repository.open_session(GROUP_CHAT_ID) is None


async def test_a_chat_has_one_lobby_and_a_player_one_game(
    service: GameService, notifier: FakeNotifier
) -> None:
    await service.new_game(GROUP_CHAT_ID, ALICE)
    await service.join(GROUP_CHAT_ID, BOB)

    with pytest.raises(GameError) as second_lobby:
        await service.new_game(GROUP_CHAT_ID, CAROL)
    with pytest.raises(GameError) as host_elsewhere:
        await service.new_game(-2002, ALICE)
    with pytest.raises(GameError) as joined_twice:
        await service.join(GROUP_CHAT_ID, BOB)
    await service.new_game(-2002, CAROL)
    with pytest.raises(GameError) as joined_elsewhere:
        await service.join(-2002, BOB)

    assert str(second_lobby.value) == messages.SESSION_ALREADY_OPEN
    assert str(host_elsewhere.value) == messages.BUSY_ELSEWHERE
    assert str(joined_twice.value) == messages.ALREADY_JOINED
    assert str(joined_elsewhere.value) == messages.BUSY_ELSEWHERE


async def test_joining_needs_a_private_chat_with_the_bot(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    notifier.unreachable = {ALICE.user_id, BOB.user_id}

    with pytest.raises(PrivateChatRequired, match="Alice, I can't message you yet"):
        await service.new_game(GROUP_CHAT_ID, ALICE)
    assert await repository.open_session(GROUP_CHAT_ID) is None

    notifier.unreachable = {BOB.user_id}
    await service.new_game(GROUP_CHAT_ID, ALICE)
    with pytest.raises(PrivateChatRequired, match="Bob, I can't message you yet"):
        await service.join(GROUP_CHAT_ID, BOB)

    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.players == [ALICE]


async def test_players_join_and_leave_the_lobby(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    with pytest.raises(GameError) as no_lobby_to_join:
        await service.join(GROUP_CHAT_ID, BOB)
    with pytest.raises(GameError) as no_lobby_to_leave:
        await service.leave(GROUP_CHAT_ID, BOB.user_id)
    await service.new_game(GROUP_CHAT_ID, ALICE)
    await service.join(GROUP_CHAT_ID, BOB)
    await service.join(GROUP_CHAT_ID, CAROL)

    assert notifier.group[-1] == "Carol joined.\nPlayers (3): Alice, Bob, Carol"

    await service.leave(GROUP_CHAT_ID, BOB.user_id)
    with pytest.raises(GameError) as not_in_lobby:
        await service.leave(GROUP_CHAT_ID, BOB.user_id)
    with pytest.raises(GameError) as host_leaves:
        await service.leave(GROUP_CHAT_ID, ALICE.user_id)

    assert notifier.group[-1] == "Bob left.\nPlayers (2): Alice, Carol"
    assert str(no_lobby_to_join.value) == messages.NO_LOBBY
    assert str(no_lobby_to_leave.value) == messages.NO_LOBBY
    assert str(not_in_lobby.value) == messages.NOT_IN_LOBBY
    assert str(host_leaves.value) == messages.HOST_CANNOT_LEAVE
    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.players == [ALICE, CAROL]
    assert await service.status_text(GROUP_CHAT_ID) == messages.lobby_status(session)


async def test_only_the_host_starts_and_a_game_needs_two_players(
    service: GameService, repository: Repository
) -> None:
    with pytest.raises(GameError) as no_lobby:
        await service.start_game(GROUP_CHAT_ID, ALICE.user_id)
    await service.new_game(GROUP_CHAT_ID, ALICE)
    with pytest.raises(GameError, match="at least 2 players"):
        await service.start_game(GROUP_CHAT_ID, ALICE.user_id)
    await service.join(GROUP_CHAT_ID, BOB)
    with pytest.raises(GameError, match="Only the host, Alice, can do that"):
        await service.start_game(GROUP_CHAT_ID, BOB.user_id)
    # Nothing can be read or played before the deal
    for not_started in (
        service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT),
        service.guess(BOB.user_id, WRONG_GUESS),
        service.scores_text(GROUP_CHAT_ID),
        service.history_text(GROUP_CHAT_ID),
    ):
        with pytest.raises(GameError, match="has not started yet"):
            await not_started

    await service.start_game(GROUP_CHAT_ID, ALICE.user_id)

    assert str(no_lobby.value) == messages.NO_LOBBY
    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.state is SessionState.PLAYING
    for too_late in (
        service.start_game(GROUP_CHAT_ID, ALICE.user_id),
        service.join(GROUP_CHAT_ID, CAROL),
        service.leave(GROUP_CHAT_ID, BOB.user_id),
    ):
        with pytest.raises(GameError, match="has (already )?started"):
            await too_late


async def test_a_game_too_big_for_the_word_pool_is_not_dealt(
    service: GameService, repository: Repository
) -> None:
    # Three players with ten rounds need 30 words, and the pool has 12
    await service.new_game(GROUP_CHAT_ID, ALICE, 10)
    await service.join(GROUP_CHAT_ID, BOB)
    await service.join(GROUP_CHAT_ID, CAROL)

    with pytest.raises(GameError) as too_big:
        await service.start_game(GROUP_CHAT_ID, ALICE.user_id)

    assert str(too_big.value) == messages.SETUP_FAILED
    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.state is SessionState.LOBBY


async def test_the_host_closes_the_lobby(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    with pytest.raises(GameError) as nothing_to_cancel:
        await service.cancel_game(GROUP_CHAT_ID, ALICE.user_id)
    await service.new_game(GROUP_CHAT_ID, ALICE)
    await service.join(GROUP_CHAT_ID, BOB)
    with pytest.raises(GameError, match="Only the host"):
        await service.cancel_game(GROUP_CHAT_ID, BOB.user_id)

    await service.cancel_game(GROUP_CHAT_ID, ALICE.user_id)

    assert str(nothing_to_cancel.value) == messages.NO_SESSION
    assert notifier.group[-1] == messages.LOBBY_CLOSED
    assert await repository.open_session(GROUP_CHAT_ID) is None
    # Both players are free to play somewhere else again
    await service.new_game(-2002, BOB)
    with pytest.raises(GameError) as no_game_yet:
        await service.scores_text(GROUP_CHAT_ID)
    assert str(no_game_yet.value) == messages.NO_GAME_YET


# Secret words


async def test_start_game_deals_and_sends_each_player_their_words(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service, rounds=2)

    state = await _state(repository)
    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.game_id == state.game_id
    assert state.status is GameStatus.GAME_SELECTING_SECRET_WORDS
    assert [player.player_id for player in state.players] == ["1", "2", "3"]
    assert notifier.group[-1] == messages.game_started(session, state)
    assert "Round 1 of 2" in notifier.group[-1]
    for player, dealt in zip(PLAYERS, state.players, strict=True):
        buttons = notifier.word_buttons(player.user_id)
        assert [button.label for button in buttons] == dealt.secret_words
        assert [button.index for button in buttons] == [0, 1]
        assert {button.round_number for button in buttons} == {1}
        assert {button.session_id for button in buttons} == {session.id}
    assert await _actions(repository, 1) == [EventAction.SETUP]


async def test_picking_secret_words_is_private_and_starts_the_prompting(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service)
    announced = len(notifier.group)

    alice_word = await _pick(service, notifier, ALICE)
    status = await service.status_text(GROUP_CHAT_ID)
    bob_word = await _pick(service, notifier, BOB)

    # Nothing is said in the group until everyone has picked
    assert len(notifier.group) == announced
    assert "Still to pick: Bob, Carol." in status

    carol_word = await _pick(service, notifier, CAROL)

    state = await _state(repository)
    assert state.status is GameStatus.GAME_PROMPTING
    assert [player.current_secret_word for player in state.players] == [
        alice_word,
        bob_word,
        carol_word,
    ]
    assert len(notifier.group) == announced + 1
    assert "Prompting order: Alice, Bob, Carol." in notifier.group[-1]
    assert '<a href="tg://user?id=1">Alice</a> is the prompter' in notifier.group[-1]
    for word in (alice_word, bob_word, carol_word):
        assert all(word not in text for text in notifier.group)
    assert await _actions(repository, 1) == [
        EventAction.SETUP,
        EventAction.SELECT_SECRET_WORD,
        EventAction.SELECT_SECRET_WORD,
        EventAction.SELECT_SECRET_WORD,
        EventAction.RANDOMIZE_ORDER,
    ]


async def test_a_secret_word_button_only_works_while_its_choice_is_open(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service, rounds=2)
    button = notifier.word_buttons(ALICE.user_id)[0]
    session_id, user_id = button.session_id, ALICE.user_id

    stale = [
        # Another game, another round, a word that was not dealt, not a player
        service.select_secret_word(user_id, 999, 1, 0),
        service.select_secret_word(user_id, session_id, 2, 0),
        service.select_secret_word(user_id, session_id, 1, 5),
        service.select_secret_word(99, session_id, 1, 0),
    ]
    for tap in stale:
        with pytest.raises(GameError) as error:
            await tap
        assert str(error.value) == messages.STALE_BUTTON

    await service.select_secret_word(user_id, session_id, 1, 0)
    with pytest.raises(GameError) as picked_twice:
        await service.select_secret_word(user_id, session_id, 1, 1)
    await _pick(service, notifier, BOB)
    await _pick(service, notifier, CAROL)
    # The choice closes once the prompting starts
    with pytest.raises(GameError) as too_late:
        await service.select_secret_word(user_id, session_id, 1, 1)

    assert str(picked_twice.value) == messages.WORD_ALREADY_PICKED
    assert str(too_late.value) == messages.STALE_BUTTON
    state = await _state(repository)
    assert state.players[0].current_secret_word == button.label


async def test_a_player_the_bot_cannot_message_is_named_and_can_ask_again(
    service: GameService, notifier: FakeNotifier
) -> None:
    await service.new_game(GROUP_CHAT_ID, ALICE)
    await service.join(GROUP_CHAT_ID, BOB)
    notifier.unreachable = {BOB.user_id}

    await service.start_game(GROUP_CHAT_ID, ALICE.user_id)

    assert notifier.group[-1].startswith(
        'I could not message <a href="tg://user?id=2">Bob</a>.'
    )
    assert notifier.private_texts(BOB.user_id) == [messages.JOINED_PRIVATE]

    # Bob starts the private chat, and the question comes again
    notifier.unreachable = set()
    await service.resend_pending(BOB.user_id)
    await service.resend_pending(99)

    assert len(notifier.word_buttons(BOB.user_id)) == 1
    await _pick_all(service, notifier, [ALICE, BOB])
    asked = len(notifier.private)
    # Nothing is pending for Bob while Alice prompts
    await service.resend_pending(BOB.user_id)
    assert len(notifier.private) == asked

    notifier.unreachable = {BOB.user_id}
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    assert notifier.group[-1].startswith("I could not message")
    notifier.unreachable = set()
    await service.resend_pending(BOB.user_id)
    await service.resend_pending(ALICE.user_id)

    assert notifier.private[-1][0] == BOB.user_id
    assert notifier.private[-1][1].startswith("Guess Alice's secret word.")


# Prompting and guessing


async def test_prompts_are_checked_and_announced(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service)
    with pytest.raises(GameError) as still_picking:
        await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await _pick_all(service, notifier)
    logged = await _actions(repository, 1)

    with pytest.raises(GameError, match="It is Alice's turn to prompt"):
        await service.prompt(GROUP_CHAT_ID, BOB.user_id, CLOSE_PROMPT)
    with pytest.raises(GameError, match="xyzzy</b> is not a word I know"):
        await service.prompt(GROUP_CHAT_ID, ALICE.user_id, UNKNOWN_PROMPT)
    for not_one_word in ("", "  ", "two words", "x" * 65):
        with pytest.raises(GameError) as usage:
            await service.prompt(GROUP_CHAT_ID, ALICE.user_id, not_one_word)
        assert str(usage.value) == messages.PROMPT_USAGE
    with pytest.raises(GameError) as no_game:
        await service.prompt(-2002, ALICE.user_id, CLOSE_PROMPT)

    # None of those was logged or used up a prompt
    assert str(still_picking.value) == messages.NOT_PROMPTING
    assert str(no_game.value) == messages.NO_SESSION
    assert await _actions(repository, 1) == logged

    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, f" {FAR_PROMPT.upper()} ")

    state = await _state(repository)
    assert state.status is GameStatus.GAME_PROMPTING
    assert state.rounds[-1].plays[0].attempts[0].prompts == [FAR_PROMPT]
    assert notifier.group[-1] == (
        "Alice prompts <b>cold</b>. Not close enough yet "
        "(1 of 10 prompts used). Prompt again.\n"
        "<b>cold</b>  10.0"
    )
    status = await service.status_text(GROUP_CHAT_ID)
    assert "Alice is prompting (attempt 1 of 3, 1 of 10 prompts used)." in status
    assert "<b>cold</b>  10.0" in status
    assert running_guess_timers() == []

    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)

    state = await _state(repository)
    assert state.status is GameStatus.GAME_GUESSING
    assert notifier.group[-1].startswith(
        "Alice prompts <b>warm</b>. That is close enough.\n"
        "<b>cold</b>  10.0\n"
        "<b>warm</b>  90.0\n\n"
        "<b>Guessing is open for 45 seconds.</b> Bob, Carol: send me your guess"
    )
    assert notifier.group[-1].endswith("<b>cold</b>  10.0\n<b>warm</b>  90.0")
    for guesser in (BOB, CAROL):
        assert notifier.private_texts(guesser.user_id)[-1] == (
            "Guess Alice's secret word.\n"
            "<b>cold</b>  10.0\n"
            "<b>warm</b>  90.0\n"
            "Send me one word here. You have 45 seconds."
        )
    assert "Guess Alice's" not in notifier.private_texts(ALICE.user_id)[-1]
    with pytest.raises(GameError) as guessing_now:
        await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    assert str(guessing_now.value) == messages.NOT_PROMPTING


async def test_the_bot_gives_a_hint_when_the_prompter_runs_out_of_prompts(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service)
    await _pick_all(service, notifier)

    for _ in range(10):
        await service.prompt(GROUP_CHAT_ID, ALICE.user_id, FAR_PROMPT)

    state = await _state(repository)
    assert state.status is GameStatus.GAME_GUESSING
    assert state.rounds[-1].plays[0].attempts[0].prompts == [FAR_PROMPT] * 10 + [
        HINTS[0]
    ]
    assert notifier.group[-1].startswith(
        "Alice prompts <b>cold</b>. That was the last of 10 prompts and none "
        "was close enough, so here is a hint from me: <b>clue</b>.\n"
        "<b>cold</b>  10.0\n"
    )
    assert notifier.group[-1].split("\n\n", 1)[0].endswith("<b>clue</b>  10.0")
    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    assert session.game_id is not None
    last_prompt = (await repository.round_events(session.game_id, 1))[-1]
    assert last_prompt.action is EventAction.PROMPT
    assert last_prompt.payload == {
        "word": FAR_PROMPT,
        "attempt": 1,
        "passed": False,
        "auto_hint": HINTS[0],
    }


async def test_guesses_stay_private_until_every_guesser_has_answered(
    service: GameService,
    repository: Repository,
    notifier: FakeNotifier,
    gate: TimerGate,
) -> None:
    await _start(service)
    words = await _pick_all(service, notifier)
    with pytest.raises(GameError) as nothing_to_guess:
        await service.guess(BOB.user_id, WRONG_GUESS)
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    announced = len(notifier.group)

    # The timer runs for the game's guess time, once it gets its turn to start
    await asyncio.sleep(0)
    assert gate.waits == [GUESS_SECONDS]
    for not_one_word in ("", "two words", "x" * 65):
        with pytest.raises(GameError) as one_word:
            await service.guess(BOB.user_id, not_one_word)
        assert str(one_word.value) == messages.GUESS_ONE_WORD
    with pytest.raises(GameError) as own_word:
        await service.guess(ALICE.user_id, WRONG_GUESS)
    with pytest.raises(GameError) as stranger:
        await service.guess(99, WRONG_GUESS)

    reply = await service.guess(BOB.user_id, f" {words[ALICE.user_id].upper()} ")
    with pytest.raises(GameError) as guessed_twice:
        await service.guess(BOB.user_id, WRONG_GUESS)

    # Bob's guess is not shown to the group while Carol can still copy it
    assert reply == messages.guess_received(words[ALICE.user_id].upper())
    assert len(notifier.group) == announced
    assert "Still to guess: Carol." in await service.status_text(GROUP_CHAT_ID)
    assert len(running_guess_timers()) == 1

    await service.guess(CAROL.user_id, WRONG_GUESS)
    await asyncio.sleep(0)

    # Bob got it, so he scores, the word is shown, and it is Bob's turn
    state = await _state(repository)
    assert state.status is GameStatus.GAME_PROMPTING
    assert _scores(state) == {"1": 0, "2": 1, "3": 0}
    assert len(notifier.group) == announced + 1
    assert notifier.group[-1] == (
        "<b>Attempt 1 on Alice's word</b>\n"
        f"Bob: <b>{words[ALICE.user_id].upper()}</b> - correct, 1 point\n"
        "Carol: <b>nope</b>\n"
        f"The word was <b>{words[ALICE.user_id]}</b>.\n\n"
        '<a href="tg://user?id=2">Bob</a> is the prompter. Send /prompt followed '
        "by one word. You have up to 10 prompts, and guessing starts as soon as "
        "one is close enough to your secret word."
    )
    # The timer is stopped, so it cannot answer for anyone later
    assert running_guess_timers() == []
    assert str(nothing_to_guess.value) == messages.NOTHING_TO_GUESS
    assert str(own_word.value) == messages.PROMPTER_CANNOT_GUESS
    assert str(stranger.value) == messages.NOT_IN_GAME
    assert str(guessed_twice.value) == messages.ALREADY_GUESSED


async def test_the_prompter_scores_and_prompts_again_when_everyone_misses(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service, rounds=2)
    words = await _pick_all(service, notifier)
    secret = words[ALICE.user_id]

    for attempt in (1, 2):
        await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
        await service.guess(BOB.user_id, WRONG_GUESS)
        await service.guess(CAROL.user_id, WRONG_GUESS)

        # The word stays hidden while Alice has attempts left
        assert secret not in notifier.group[-1]
        assert f"Nobody got it, so Alice earns {attempt} point" in notifier.group[-1]
        assert (
            f"prompts again for the same word (attempt {attempt + 1} of 3)"
            in notifier.group[-1]
        )
    history = await service.history_text(GROUP_CHAT_ID)
    assert secret not in history
    status = await service.status_text(GROUP_CHAT_ID)
    assert "Attempt 1:\n<b>warm</b>  90.0" in status
    assert "Attempt 2:\n<b>warm</b>  90.0" in status

    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    guess_request = notifier.private_texts(BOB.user_id)[-1]
    assert "Attempt 1:\n<b>warm</b>  90.0" in guess_request
    assert "Attempt 2:\n<b>warm</b>  90.0" in guess_request
    assert "Attempt 3:\n<b>warm</b>  90.0" in guess_request
    await service.guess(BOB.user_id, WRONG_GUESS)
    await service.guess(CAROL.user_id, WRONG_GUESS)

    # 1 + 2 + 3 points for the three attempts, and the third one ends the play
    state = await _state(repository)
    assert _scores(state) == {"1": 6, "2": 0, "3": 0}
    assert "Nobody got it, so Alice earns 3 points." in notifier.group[-1]
    assert f"The word was <b>{secret}</b>." in notifier.group[-1]
    assert '<a href="tg://user?id=2">Bob</a> is the prompter' in notifier.group[-1]
    assert f"The word was <b>{secret}</b>." in await service.history_text(GROUP_CHAT_ID)


async def test_the_timer_answers_for_guessers_who_send_nothing(
    service: GameService,
    repository: Repository,
    notifier: FakeNotifier,
    gate: TimerGate,
) -> None:
    await _start(service)
    words = await _pick_all(service, notifier)
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.guess(BOB.user_id, words[ALICE.user_id])

    await gate.expire()

    state = await _state(repository)
    assert state.status is GameStatus.GAME_PROMPTING
    assert _scores(state) == {"1": 0, "2": 1, "3": 0}
    assert notifier.group[-1].startswith(
        "Time is up. No answer from Carol.\n\n"
        "<b>Attempt 1 on Alice's word</b>\n"
        f"Bob: <b>{words[ALICE.user_id]}</b> - correct, 1 point\n"
        "Carol: no answer\n"
    )
    assert (await _actions(repository, 1))[-4:] == [
        EventAction.PROMPT,
        EventAction.GUESS,
        EventAction.GUESS_TIMEOUT,
        EventAction.SCORE,
    ]
    history = await service.history_text(GROUP_CHAT_ID)
    assert "Bob sent a guess.\nCarol ran out of time." in history
    with pytest.raises(GameError) as too_late:
        await service.guess(CAROL.user_id, words[ALICE.user_id])
    assert str(too_late.value) == messages.NOTHING_TO_GUESS


async def test_a_timer_for_an_attempt_that_is_over_does_nothing(
    service: GameService,
    repository: Repository,
    notifier: FakeNotifier,
    gate: TimerGate,
) -> None:
    await _start(service, rounds=2, players=[ALICE, BOB])
    await _pick_all(service, notifier, [ALICE, BOB])
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    state = await _state(repository)
    stale_key = (str(state.game_id), 1, "1", 1)
    await service.guess(BOB.user_id, WRONG_GUESS)
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    announced = len(notifier.group)

    # A timer for attempt 1 that somehow outlived it leaves attempt 2 alone
    await service._time_out_guesses(GROUP_CHAT_ID, stale_key)
    await service._time_out_guesses(-2002, stale_key)

    state = await _state(repository)
    assert state.status is GameStatus.GAME_GUESSING
    assert len(notifier.group) == announced
    assert len(running_guess_timers()) == 1


# A whole game


async def test_three_players_play_two_rounds_to_a_final_ranking(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service, rounds=2)
    words = await _pick_all(service, notifier)

    # Round 1. Alice: Bob gets her word at once.
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.guess(BOB.user_id, words[ALICE.user_id])
    await service.guess(CAROL.user_id, WRONG_GUESS)
    # Bob: both miss, then Alice gets it on the second attempt.
    await service.prompt(GROUP_CHAT_ID, BOB.user_id, CLOSE_PROMPT)
    await service.guess(ALICE.user_id, WRONG_GUESS)
    await service.guess(CAROL.user_id, WRONG_GUESS)
    await service.prompt(GROUP_CHAT_ID, BOB.user_id, CLOSE_PROMPT)
    await service.guess(ALICE.user_id, words[BOB.user_id])
    await service.guess(CAROL.user_id, WRONG_GUESS)
    # Carol: nobody gets it in three attempts.
    for _ in range(3):
        await service.prompt(GROUP_CHAT_ID, CAROL.user_id, CLOSE_PROMPT)
        await service.guess(ALICE.user_id, WRONG_GUESS)
        await service.guess(BOB.user_id, WRONG_GUESS)

    state = await _state(repository)
    assert state.status is GameStatus.GAME_SELECTING_SECRET_WORDS
    assert state.current_round == 2
    assert _scores(state) == {"1": 1, "2": 2, "3": 6}
    assert notifier.group[-1].endswith(
        "<b>Round 2 of 2</b>\n"
        "I have sent each of you your secret words in private. "
        "Pick the one to hide this round.\n"
        "Scores: Carol: 6, Bob: 2, Alice: 1"
    )
    # Only the word that was not used in round 1 is offered
    for player in PLAYERS:
        [button] = notifier.word_buttons(player.user_id)
        assert button.round_number == 2
        assert button.label != words[player.user_id]

    # Round 2. Everyone gets every word, and the prompter earns nothing.
    words = await _pick_all(service, notifier)
    for prompter in PLAYERS:
        await _everyone_guesses_right(service, prompter, words[prompter.user_id])

    state = await _state(repository)
    assert state.status is GameStatus.GAME_COMPLETED
    assert _scores(state) == {"1": 3, "2": 4, "3": 8}
    assert notifier.group[-1].endswith(
        "<b>The game is over.</b> Final ranking:\n"
        "1. Carol: 8 points\n"
        "2. Bob: 4 points\n"
        "3. Alice: 3 points\n"
        "Play again with /newgame."
    )
    assert running_guess_timers() == []
    # The chat is free for a new game, and the finished one can still be read
    assert await repository.open_session(GROUP_CHAT_ID) is None
    with pytest.raises(GameError) as no_session:
        await service.status_text(GROUP_CHAT_ID)
    assert str(no_session.value) == messages.NO_SESSION
    assert await service.scores_text(GROUP_CHAT_ID) == (
        "<b>Scores of the last game:</b>\nCarol: 8\nBob: 4\nAlice: 3"
    )
    assert (await _actions(repository, 2))[-1] is EventAction.FINALIZE
    last_round = await service.history_text(GROUP_CHAT_ID)
    assert last_round.startswith("<b>Round 2</b>\nAlice picked a secret word.")
    assert last_round.endswith(
        "The game ended. Final ranking: 1. Carol (8), 2. Bob (4), 3. Alice (3)."
    )
    first_round = await service.history_text(GROUP_CHAT_ID, 1)
    assert first_round.startswith(
        "<b>Round 1</b>\n"
        "The secret words were dealt to Alice, Bob, Carol.\n"
        "Alice picked a secret word.\n"
        "Bob picked a secret word.\n"
        "Carol picked a secret word.\n"
        "Prompting order: Alice, Bob, Carol.\n"
        "Alice prompted <b>warm</b>  90.0.\n"
        "Bob sent a guess.\n"
        "Carol sent a guess.\n"
        "<b>Attempt 1 on Alice's word</b>\n"
    )
    with pytest.raises(GameError, match="Choose a round from 1 to 2"):
        await service.history_text(GROUP_CHAT_ID, 3)
    await service.new_game(GROUP_CHAT_ID, ALICE)


async def test_the_host_cancels_a_running_game(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service)
    words = await _pick_all(service, notifier)
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.guess(BOB.user_id, words[ALICE.user_id])
    with pytest.raises(GameError, match="Only the host"):
        await service.cancel_game(GROUP_CHAT_ID, BOB.user_id)

    await service.cancel_game(GROUP_CHAT_ID, ALICE.user_id)
    await asyncio.sleep(0)

    state = await _state(repository)
    assert state.status is GameStatus.GAME_CANCELLED
    assert state.rankings == []
    assert notifier.group[-1].startswith("The host cancelled the game.")
    assert running_guess_timers() == []
    assert await repository.open_session(GROUP_CHAT_ID) is None
    assert (await _actions(repository, 1))[-1] is EventAction.CANCEL
    assert (await service.history_text(GROUP_CHAT_ID)).endswith(
        "Alice cancelled the game."
    )
    with pytest.raises(GameError) as not_in_game:
        await service.guess(CAROL.user_id, WRONG_GUESS)
    assert str(not_in_game.value) == messages.NOT_IN_GAME


# Rewinding


async def test_the_host_rewinds_a_running_game_to_the_start_of_a_round(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service, rounds=2)
    first_words = await _pick_all(service, notifier)
    for prompter in PLAYERS:
        await _everyone_guesses_right(service, prompter, first_words[prompter.user_id])
    start_of_round_2 = await _state(repository)
    # Round 2 gets as far as a guess before the host rewinds it
    await _pick_all(service, notifier)
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.guess(BOB.user_id, WRONG_GUESS)
    with pytest.raises(GameError, match="Only the host"):
        await service.restore_round(GROUP_CHAT_ID, BOB.user_id, 2)
    for out_of_range in (0, 3):
        with pytest.raises(GameError, match="Choose a round from 1 to 2"):
            await service.restore_round(GROUP_CHAT_ID, ALICE.user_id, out_of_range)
    asked = len(notifier.private)

    await service.restore_round(GROUP_CHAT_ID, ALICE.user_id, 2)
    await asyncio.sleep(0)

    state = await _state(repository)
    assert state == start_of_round_2
    assert state.status is GameStatus.GAME_SELECTING_SECRET_WORDS
    assert _scores(state) == {"1": 2, "2": 2, "3": 2}
    assert running_guess_timers() == []
    assert notifier.group[-1].startswith(
        "The host rewound the game to the start of round 2."
    )
    # Everyone is asked for their round 2 word again
    assert [to for to, _, _ in notifier.private[asked:]] == [1, 2, 3]
    assert await _actions(repository, 2) == [EventAction.RESTORE_ROUND]
    # Three picks, the order, a prompt and a guess were dropped from round 2
    assert await service.history_text(GROUP_CHAT_ID) == (
        "<b>Round 2</b>\n"
        "Alice rewound the game to the start of this round.\n"
        "6 earlier actions were undone by a rewind and stay in the log."
    )
    with pytest.raises(GameError) as nothing_to_guess:
        await service.guess(CAROL.user_id, WRONG_GUESS)
    assert str(nothing_to_guess.value) == messages.NOTHING_TO_GUESS

    await service.restore_round(GROUP_CHAT_ID, ALICE.user_id, 1)

    # Back at the deal: no scores, and both words can be picked again
    state = await _state(repository)
    assert state.current_round == 1
    assert _scores(state) == {"1": 0, "2": 0, "3": 0}
    assert len(notifier.word_buttons(BOB.user_id)) == 2
    with pytest.raises(GameError, match="round 1, so that is the only round"):
        await service.restore_round(GROUP_CHAT_ID, ALICE.user_id, 2)
    with pytest.raises(GameError, match="round 1, so that is the only round"):
        await service.history_text(GROUP_CHAT_ID, 2)

    # The game plays on from there to its end
    for _ in range(2):
        words = await _pick_all(service, notifier)
        for prompter in PLAYERS:
            await _everyone_guesses_right(service, prompter, words[prompter.user_id])
    state = await _state(repository)
    assert state.status is GameStatus.GAME_COMPLETED
    assert _scores(state) == {"1": 4, "2": 4, "3": 4}
    with pytest.raises(GameError) as game_over:
        await service.restore_round(GROUP_CHAT_ID, ALICE.user_id, 1)
    assert str(game_over.value) == messages.NO_SESSION


# Restarting


async def test_a_new_service_resumes_guessing_from_the_database(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service)
    words = await _pick_all(service, notifier)
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.guess(BOB.user_id, words[ALICE.user_id])
    await service.shutdown()
    assert running_guess_timers() == []
    after_restart = FakeNotifier()
    gate = TimerGate()
    restarted = GameService(
        repository, after_restart, guess_seconds=GUESS_SECONDS, sleep=gate.sleep
    )

    await restarted.resume()

    # Only Carol, who has not guessed, is asked again, and the timer runs again
    assert after_restart.group[-1].startswith(
        "I am back after a restart.\n\n"
        "<b>Guessing is open for 45 seconds.</b> Carol: send me your guess"
    )
    assert [to for to, _, _ in after_restart.private] == [CAROL.user_id]
    assert len(running_guess_timers()) == 1

    await gate.expire()

    state = await _state(repository)
    assert state.status is GameStatus.GAME_PROMPTING
    assert _scores(state) == {"1": 0, "2": 1, "3": 0}
    await restarted.prompt(GROUP_CHAT_ID, BOB.user_id, FAR_PROMPT)
    await restarted.shutdown()


async def test_resume_takes_the_step_the_bot_stopped_before(
    service: GameService, repository: Repository, notifier: FakeNotifier
) -> None:
    await _start(service, players=[ALICE, BOB])
    words = await _pick_all(service, notifier, [ALICE, BOB])
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.shutdown()
    # The last guess was logged, but the bot stopped before it scored it
    state = await _state(repository)
    core.guessing_words(state, "2", words[ALICE.user_id])
    await repository.append_event(
        state, action=EventAction.GUESS, round_number=1, actor_id="2"
    )
    assert state.status is GameStatus.GAME_SCORING
    after_restart = FakeNotifier()
    restarted = GameService(repository, after_restart, sleep=TimerGate().sleep)

    await restarted.resume()

    state = await _state(repository)
    assert state.status is GameStatus.GAME_PROMPTING
    assert _scores(state) == {"1": 0, "2": 1}
    assert after_restart.group == [
        "I am back after a restart.\n\n"
        "<b>Attempt 1 on Alice's word</b>\n"
        f"Bob: <b>{words[ALICE.user_id]}</b> - correct, 1 point\n"
        f"The word was <b>{words[ALICE.user_id]}</b>.\n\n"
        + messages.prompter_turn(
            await _session(repository),
            state,
        )
    ]
    # A game that is waiting for a player needs nothing on a restart
    await restarted.resume()
    assert len(after_restart.group) == 1
    await restarted.shutdown()


async def test_resume_carries_on_with_the_other_games_when_one_fails(
    service: GameService,
    repository: Repository,
    notifier: FakeNotifier,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _start(service, players=[ALICE, BOB])
    await _pick_all(service, notifier, [ALICE, BOB])
    await service.prompt(GROUP_CHAT_ID, ALICE.user_id, CLOSE_PROMPT)
    await service.shutdown()

    async def broken(chat_id: int, text: str) -> None:
        raise RuntimeError("Telegram is down")

    monkeypatch.setattr(notifier, "send_group", broken)

    await service.resume()

    assert "Could not resume the game in chat -1001" in caplog.text
    assert running_guess_timers() == []


async def _session(repository: Repository):
    session = await repository.open_session(GROUP_CHAT_ID)
    assert session is not None
    return session
