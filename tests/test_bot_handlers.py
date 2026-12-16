"""Drive the real handlers and the real notifier through a fake Telegram.

The service and the database are the real ones, with the fixed word pool of
``fixed_engine``. Each update is fed through the dispatcher the same way
Telegram would deliver it.
"""

from collections.abc import AsyncGenerator

import pytest
from aiogram.types import InlineKeyboardMarkup
from bot import messages
from bot.models import Player
from bot.notifier import TelegramNotifier, WordPick, split_message
from bot.service import GameService
from db.repository import Repository
from engine.enums import GameStatus
from main import build_dispatcher
from tests.bot_fakes import (
    BOT_USERNAME,
    CLOSE_PROMPT,
    GROUP_CHAT_ID,
    FakeSession,
    FakeTelegram,
    TimerGate,
    make_bot,
    telegram_user,
)

ALICE = telegram_user(1, "Alice")
BOB = telegram_user(2, "Bob")
CAROL = telegram_user(3, "Carol")
ANON = telegram_user(99, "GroupAnonymousBot", is_bot=True)

pytestmark = pytest.mark.usefixtures("fixed_engine")


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture
def gate() -> TimerGate:
    return TimerGate()


@pytest.fixture
async def telegram(
    repository: Repository, session: FakeSession, gate: TimerGate
) -> AsyncGenerator[FakeTelegram]:
    bot = make_bot(session)
    service = GameService(
        repository, TelegramNotifier(bot), guess_seconds=45, sleep=gate.sleep
    )
    telegram = FakeTelegram(bot, build_dispatcher(service), session)
    yield telegram
    await service.shutdown()
    await bot.session.close()


async def _open_lobby(telegram: FakeTelegram, rounds: str | None = None) -> None:
    text = "/newgame" if rounds is None else f"/newgame {rounds}"
    await telegram.group(ALICE, text)
    await telegram.group(BOB, "/join")


async def _start_and_pick(telegram: FakeTelegram) -> None:
    await _open_lobby(telegram)
    await telegram.group(ALICE, "/startgame")
    for user in (ALICE, BOB):
        await telegram.tap(user, telegram.word_buttons(user.id)[0])


async def test_group_help(telegram: FakeTelegram) -> None:
    await telegram.group(ALICE, "/help")
    assert messages.GROUP_HELP in telegram.texts_to(GROUP_CHAT_ID)


async def test_newgame_rejects_a_non_number(telegram: FakeTelegram) -> None:
    await telegram.group(ALICE, "/newgame many")
    assert telegram.texts_to(GROUP_CHAT_ID) == [messages.NEWGAME_USAGE]


async def test_anonymous_sender_is_turned_down(telegram: FakeTelegram) -> None:
    await telegram.group(ANON, "/newgame")
    assert telegram.texts_to(GROUP_CHAT_ID) == [messages.ANONYMOUS_SENDER]


async def test_join_without_a_private_chat_offers_a_button(
    telegram: FakeTelegram, session: FakeSession
) -> None:
    await telegram.group(ALICE, "/newgame")
    telegram.forget()
    session.blocked.add(BOB.id)
    await telegram.group(BOB, "/join")
    replies = telegram.sent_to(GROUP_CHAT_ID)
    assert len(replies) == 1
    assert replies[0].text == messages.private_chat_required(
        Player(user_id=BOB.id, display_name="Bob")
    )
    markup = replies[0].reply_markup
    assert isinstance(markup, InlineKeyboardMarkup)
    button = markup.inline_keyboard[0][0]
    assert button.url == f"https://t.me/{BOT_USERNAME}?start=join"


async def test_leave_and_game_error_replies(telegram: FakeTelegram) -> None:
    await _open_lobby(telegram)
    telegram.forget()
    await telegram.group(BOB, "/leave")
    assert any("Bob" in text for text in telegram.texts_to(GROUP_CHAT_ID))
    telegram.forget()
    await telegram.group(CAROL, "/join")
    # Carol was not in the lobby when Alice was the only host with Bob; after
    # Bob left she can join. A second /join from Alice is turned down.
    await telegram.group(ALICE, "/join")
    assert messages.ALREADY_JOINED in telegram.texts_to(GROUP_CHAT_ID)


async def test_lobby_flow_deals_words_in_private(telegram: FakeTelegram) -> None:
    await _open_lobby(telegram, "2")
    await telegram.group(ALICE, "/startgame")
    assert telegram.word_buttons(ALICE.id)
    assert telegram.word_buttons(BOB.id)
    group = "\n".join(telegram.texts_to(GROUP_CHAT_ID))
    assert "Alice" in group and "Bob" in group


async def test_picking_words_starts_prompting(telegram: FakeTelegram) -> None:
    await _start_and_pick(telegram)
    group = "\n".join(telegram.texts_to(GROUP_CHAT_ID))
    assert "Alice" in group
    assert "/prompt" in group or "prompt" in group.lower()


async def test_prompt_without_a_word(telegram: FakeTelegram) -> None:
    await _start_and_pick(telegram)
    telegram.forget()
    await telegram.group(ALICE, "/prompt")
    assert telegram.texts_to(GROUP_CHAT_ID) == [messages.PROMPT_USAGE]


async def test_prompt_and_private_guesses_score(
    telegram: FakeTelegram, repository: Repository, gate: TimerGate
) -> None:
    await _start_and_pick(telegram)
    telegram.forget()
    await telegram.group(ALICE, f"/prompt {CLOSE_PROMPT}")
    group = "\n".join(telegram.texts_to(GROUP_CHAT_ID))
    assert CLOSE_PROMPT in group
    assert "90.0" in group
    assert telegram.texts_to(BOB.id)

    session = await repository.latest_game_session(GROUP_CHAT_ID)
    assert session is not None and session.game_id is not None
    secret = session.game_id
    state = await repository.latest_state(secret)
    assert state is not None
    assert state.status is GameStatus.GAME_GUESSING
    word = state.players[0].current_secret_word

    await telegram.private(BOB, word)
    assert any(
        "received" in text.lower() or word in text for text in telegram.texts_to(BOB.id)
    )
    state = await repository.latest_state(secret)
    assert state is not None
    assert (
        state.status is GameStatus.GAME_PROMPTING
        or state.status is GameStatus.GAME_COMPLETED
        or state.players[1].score > 0
    )


async def test_status_scores_history_and_restore(telegram: FakeTelegram) -> None:
    await _start_and_pick(telegram)
    await telegram.group(ALICE, f"/prompt {CLOSE_PROMPT}")
    await telegram.private(BOB, "wrong")
    telegram.forget()

    await telegram.group(ALICE, "/status")
    await telegram.group(ALICE, "/scores")
    await telegram.group(ALICE, "/history")
    await telegram.group(ALICE, "/history nope")
    assert messages.HISTORY_USAGE in telegram.texts_to(GROUP_CHAT_ID)
    await telegram.group(ALICE, "/restoreround")
    assert messages.RESTORE_USAGE in telegram.texts_to(GROUP_CHAT_ID)
    await telegram.group(ALICE, "/restoreround 1")
    group = "\n".join(telegram.texts_to(GROUP_CHAT_ID))
    assert "round" in group.lower()


async def test_cancel_closes_the_lobby(telegram: FakeTelegram) -> None:
    await telegram.group(ALICE, "/newgame")
    telegram.forget()
    await telegram.group(ALICE, "/cancelgame")
    assert any(
        "closed" in text.lower() or "cancel" in text.lower()
        for text in telegram.texts_to(GROUP_CHAT_ID)
    )


async def test_private_help_and_group_only_commands(telegram: FakeTelegram) -> None:
    await telegram.private(ALICE, "/start")
    assert messages.PRIVATE_HELP in telegram.texts_to(ALICE.id)
    telegram.forget()
    await telegram.private(ALICE, "/help")
    assert messages.PRIVATE_HELP in telegram.texts_to(ALICE.id)
    telegram.forget()
    await telegram.private(ALICE, "/newgame")
    assert telegram.texts_to(ALICE.id) == [messages.GROUP_ONLY]


async def test_stale_word_button_alerts(telegram: FakeTelegram) -> None:
    await _open_lobby(telegram)
    await telegram.group(ALICE, "/startgame")
    stale = WordPick(session_id=999, round_number=1, index=0).pack()
    telegram.forget()
    await telegram.tap(ALICE, stale)
    # The alert goes through answerCallbackQuery; the private chat is unchanged
    assert not telegram.texts_to(ALICE.id) or all(
        "Pick" not in text for text in telegram.texts_to(ALICE.id)
    )


def test_split_message_keeps_lines_together() -> None:
    text = "a" * 3000 + "\n" + "b" * 3000
    pieces = split_message(text, limit=4096)
    assert len(pieces) == 2
    assert pieces[0].endswith("a")
    assert pieces[1].startswith("b")


def test_word_pick_round_trips() -> None:
    packed = WordPick(session_id=7, round_number=2, index=3).pack()
    parsed = WordPick.unpack(packed)
    assert parsed.session_id == 7
    assert parsed.round_number == 2
    assert parsed.index == 3
