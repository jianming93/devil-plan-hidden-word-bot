from pathlib import Path

import pytest
from bot.models import EventAction, Player, Session, SessionState
from db.repository import Repository
from engine.enums import GameStatus, SimilarityMode
from engine.models import GameSettings, GameState, PlayerState

CHAT_ID = -100
ALICE = Player(user_id=1, display_name="Alice")
BOB = Player(user_id=2, display_name="Bob")
CAROL = Player(user_id=3, display_name="Carol")
SETTINGS = GameSettings(total_rounds=3, similarity_mode=SimilarityMode.WORD2VEC)


def _state() -> GameState:
    """Return a freshly dealt three-round game for Alice and Bob."""
    return GameState(
        game_settings=SETTINGS,
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        total_rounds=3,
        players=[
            PlayerState(
                player_id=player.player_id,
                secret_words=["apple", "bridge", "candle"],
                used_secret_words=set(),
                current_secret_word="",
                score=0,
            )
            for player in (ALICE, BOB)
        ],
        current_prompter_index=0,
    )


async def _lobby(repository: Repository, chat_id: int = CHAT_ID) -> Session:
    session = await repository.create_session(chat_id, ALICE, SETTINGS)
    assert session is not None
    return session


async def _game(repository: Repository) -> tuple[Session, GameState]:
    """Open a lobby with Alice and Bob and log its deal."""
    session = await _lobby(repository)
    assert await repository.add_player(session.id, BOB)
    state = _state()
    await repository.start_game(session.id, state, {"players": ["1", "2"]})
    return session, state


async def _advance_round(repository: Repository, state: GameState) -> int:
    """Log the scoring that ends the current round, giving Alice a point."""
    round_number = state.current_round
    state.players[0].score += 1
    state.current_round += 1
    return await repository.append_event(
        state, action=EventAction.SCORE, round_number=round_number
    )


async def _log(repository: Repository, state: GameState) -> list[tuple]:
    """Return (seq, action, round, round after, superseded) for the whole game."""
    return [
        (
            event.seq,
            event.action,
            event.round_number,
            event.round_after,
            event.superseded,
        )
        for round_number in range(1, state.total_rounds + 1)
        for event in await repository.round_events(state.game_id, round_number)
    ]


async def test_open_creates_the_folder_and_keeps_what_was_saved(
    tmp_path: Path,
) -> None:
    path = tmp_path / "new" / "folder" / "games.sqlite3"

    repository = await Repository.open(path)
    await _lobby(repository)
    await repository.close()
    reopened = await Repository.open(path)
    session = await reopened.open_session(CHAT_ID)
    await reopened.close()

    assert path.is_file()
    assert session is not None
    assert session.players == [ALICE]


async def test_create_session_opens_a_lobby_with_the_host(
    repository: Repository,
) -> None:
    session = await _lobby(repository)

    assert session.chat_id == CHAT_ID
    assert session.host_user_id == ALICE.user_id
    assert session.state is SessionState.LOBBY
    assert session.game_id is None
    assert session.settings == SETTINGS
    assert session.players == [ALICE]
    assert await repository.get_session(session.id) == session
    assert await repository.open_session(CHAT_ID) == session
    assert await repository.active_session_for_user(ALICE.user_id) == session


async def test_a_chat_has_one_open_session_and_a_player_is_in_one(
    repository: Repository,
) -> None:
    session = await _lobby(repository)

    # Bob cannot open a second lobby here, and Alice cannot open one elsewhere
    assert await repository.create_session(CHAT_ID, BOB, SETTINGS) is None
    assert await repository.create_session(-200, ALICE, SETTINGS) is None
    assert await repository.open_session(-200) is None
    assert await repository.active_session_for_user(BOB.user_id) is None

    await repository.end_session(session.id)

    assert await repository.open_session(CHAT_ID) is None
    assert await repository.active_session_for_user(ALICE.user_id) is None
    assert await repository.create_session(CHAT_ID, BOB, SETTINGS) is not None
    assert await repository.create_session(-200, ALICE, SETTINGS) is not None


async def test_players_join_and_leave_a_lobby(repository: Repository) -> None:
    session = await _lobby(repository)
    other = await repository.create_session(-200, CAROL, SETTINGS)
    assert other is not None

    assert await repository.add_player(session.id, BOB)
    # Bob is already in, and Carol is in the other chat's lobby
    assert not await repository.add_player(session.id, BOB)
    assert not await repository.add_player(session.id, CAROL)
    assert not await repository.add_player(999, Player(user_id=4, display_name="Dan"))
    joined = await repository.get_session(session.id)
    assert joined is not None
    assert joined.players == [ALICE, BOB]

    assert await repository.remove_player(session.id, BOB.user_id)
    assert not await repository.remove_player(session.id, BOB.user_id)
    left = await repository.get_session(session.id)
    assert left is not None
    assert left.players == [ALICE]
    assert await repository.get_session(999) is None


async def test_start_game_logs_the_deal_and_closes_the_lobby_to_players(
    repository: Repository,
) -> None:
    session, state = await _game(repository)

    started = await repository.get_session(session.id)
    assert started is not None
    assert started.state is SessionState.PLAYING
    assert started.game_id == state.game_id
    assert await repository.latest_state(state.game_id) == state
    assert await repository.playing_sessions() == [started]
    assert await repository.latest_game_session(CHAT_ID) == started
    [deal] = await repository.round_events(state.game_id, 1)
    assert deal.seq == 1
    assert deal.action is EventAction.SETUP
    assert deal.actor_id is None
    assert deal.payload == {"players": ["1", "2"]}
    assert deal.status_after is GameStatus.GAME_SELECTING_SECRET_WORDS
    # Nobody joins or leaves once the game is dealt
    assert not await repository.add_player(session.id, CAROL)
    assert not await repository.remove_player(session.id, BOB.user_id)


async def test_start_game_changes_nothing_when_the_session_is_not_a_lobby(
    repository: Repository,
) -> None:
    session, _ = await _game(repository)
    second_deal = _state()

    with pytest.raises(LookupError):
        await repository.start_game(session.id, second_deal, {})

    assert await repository.latest_state(second_deal.game_id) is None
    assert await repository.round_events(second_deal.game_id, 1) == []


async def test_append_event_numbers_the_actions_and_keeps_each_snapshot(
    repository: Repository,
) -> None:
    session, state = await _game(repository)

    state.players[0].current_secret_word = "apple"
    picked = await repository.append_event(
        state,
        action=EventAction.SELECT_SECRET_WORD,
        round_number=1,
        actor_id="1",
        payload={"word": "apple"},
    )
    scored = await _advance_round(repository, state)

    assert (picked, scored) == (2, 3)
    assert await repository.latest_state(state.game_id) == state
    assert await _log(repository, state) == [
        (1, EventAction.SETUP, 1, 1, False),
        (2, EventAction.SELECT_SECRET_WORD, 1, 1, False),
        # The scoring that ends round 1 belongs to round 1, and leaves round 2
        (3, EventAction.SCORE, 1, 2, False),
    ]
    events = await repository.round_events(state.game_id, 1)
    assert events[1].actor_id == "1"
    assert events[1].payload == {"word": "apple"}
    # The session stays open until an action ends it
    assert await repository.open_session(CHAT_ID) is not None
    state.status = GameStatus.GAME_CANCELLED
    await repository.append_event(
        state, action=EventAction.CANCEL, round_number=2, ends_session=True
    )
    assert await repository.open_session(CHAT_ID) is None
    ended = await repository.latest_game_session(CHAT_ID)
    assert ended is not None
    assert ended.id == session.id
    assert ended.state is SessionState.ENDED


async def test_restore_round_rewinds_to_the_snapshot_that_started_the_round(
    repository: Repository,
) -> None:
    _, state = await _game(repository)
    await _advance_round(repository, state)
    start_of_round_2 = state.model_copy(deep=True)
    state.players[1].score += 5
    await repository.append_event(
        state, action=EventAction.PROMPT, round_number=2, actor_id="1"
    )
    await _advance_round(repository, state)
    await repository.append_event(
        state, action=EventAction.PROMPT, round_number=3, actor_id="1"
    )

    restored = await repository.restore_round(state.game_id, 2, actor_id="1")

    assert restored == start_of_round_2
    assert await repository.latest_state(state.game_id) == start_of_round_2
    assert await _log(repository, state) == [
        (1, EventAction.SETUP, 1, 1, False),
        (2, EventAction.SCORE, 1, 2, False),
        # Everything after the start of round 2 is kept, but no longer live
        (3, EventAction.PROMPT, 2, 2, True),
        (4, EventAction.SCORE, 2, 3, True),
        (6, EventAction.RESTORE_ROUND, 2, 2, False),
        (5, EventAction.PROMPT, 3, 3, True),
    ]
    rewind = (await repository.round_events(state.game_id, 2))[-1]
    assert rewind.actor_id == "1"
    assert rewind.payload == {
        "round": 2,
        "from_round": 3,
        "restored_seq": 2,
        "superseded_count": 3,
    }


async def test_restore_round_uses_the_replayed_round_after_an_earlier_rewind(
    repository: Repository,
) -> None:
    _, state = await _game(repository)
    dealt = state.model_copy(deep=True)
    await _advance_round(repository, state)

    # Back to the deal, then round 1 is played again with a different result
    replay = await repository.restore_round(state.game_id, 1)
    assert replay == dealt
    replay.players[1].score += 7
    await _advance_round(repository, replay)
    await repository.append_event(
        replay, action=EventAction.PROMPT, round_number=2, actor_id="2"
    )
    restored = await repository.restore_round(state.game_id, 2)

    # Round 2 starts from the replay, not from the round 1 that was dropped
    assert [player.score for player in restored.players] == [1, 7]
    assert await _log(repository, state) == [
        (1, EventAction.SETUP, 1, 1, False),
        (2, EventAction.SCORE, 1, 2, True),
        (3, EventAction.RESTORE_ROUND, 1, 1, False),
        (4, EventAction.SCORE, 1, 2, False),
        (5, EventAction.PROMPT, 2, 2, True),
        (6, EventAction.RESTORE_ROUND, 2, 2, False),
    ]


async def test_restore_round_changes_nothing_for_a_round_the_game_never_reached(
    repository: Repository,
) -> None:
    _, state = await _game(repository)
    await _advance_round(repository, state)

    with pytest.raises(LookupError):
        await repository.restore_round(state.game_id, 3)

    assert await repository.latest_state(state.game_id) == state
    assert await _log(repository, state) == [
        (1, EventAction.SETUP, 1, 1, False),
        (2, EventAction.SCORE, 1, 2, False),
    ]


async def test_games_keep_separate_logs(repository: Repository) -> None:
    _, first = await _game(repository)
    other = await repository.create_session(-200, CAROL, SETTINGS)
    assert other is not None
    second = _state()
    await repository.start_game(other.id, second, {})
    await _advance_round(repository, second)

    assert await repository.latest_state(first.game_id) == first
    assert [
        event.seq for event in await repository.round_events(second.game_id, 1)
    ] == [
        1,
        2,
    ]
    assert len(await repository.playing_sessions()) == 2
    assert await repository.active_session_for_user(CAROL.user_id) == (
        await repository.get_session(other.id)
    )
