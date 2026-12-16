"""Stand-ins the bot tests share.

``FixedSimilarityModel`` replaces the word vectors, ``FakeNotifier`` records
what the service sends, and ``FakeTelegram`` runs the real handlers and the
real notifier against a Telegram session that only records requests.
"""

import asyncio
from collections.abc import AsyncGenerator, Collection, Sequence
from datetime import UTC, datetime
from itertools import count
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.base import BaseSession
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramForbiddenError
from aiogram.methods import GetMe, SendMessage, TelegramMethod
from aiogram.types import BotFullInfo, CallbackQuery, Chat, Message, Update, User
from bot.models import WordButton
from engine.enums import SimilarityMetric
from inference.base import UnknownWordError

# The words every game in the bot tests is dealt from
WORD_POOL = [
    "apple",
    "bridge",
    "candle",
    "desert",
    "engine",
    "forest",
    "garden",
    "harbor",
    "island",
    "jacket",
    "kettle",
    "ladder",
]
# A prompt that passes the similarity threshold, whatever the secret word is
CLOSE_PROMPT = "warm"
# A prompt the model knows but that does not pass
FAR_PROMPT = "cold"
# A prompt the model does not know
UNKNOWN_PROMPT = "xyzzy"
# The hints the model picks when a prompter runs out of prompts, in order
HINTS = ["clue", "tip", "nudge"]

GROUP_CHAT_ID = -1001
BOT_USERNAME = "hidden_word_bot"


class FixedSimilarityModel:
    """Scores a prompt by the prompt alone, so a test knows what will pass."""

    def contains(self, word: str) -> bool:
        return word in WORD_POOL or word in (CLOSE_PROMPT, FAR_PROMPT, *HINTS)

    def compute_similarity_score(
        self, word: str, secret_word: str, metric: SimilarityMetric
    ) -> float:
        if not self.contains(word):
            raise UnknownWordError(f"{word!r} is not a word the model knows")
        return 0.9 if word == CLOSE_PROMPT else 0.1

    def auto_select_word_hint(
        self, secret_word: str, exclude: Collection[str] = ()
    ) -> str:
        return next(hint for hint in HINTS if hint not in exclude)


class FakeNotifier:
    """Records what the service sends, and can refuse private messages."""

    def __init__(self) -> None:
        self.group: list[str] = []
        self.private: list[tuple[int, str, list[WordButton]]] = []
        # The users Telegram would not let the bot message
        self.unreachable: set[int] = set()

    async def send_group(self, chat_id: int, text: str) -> None:
        self.group.append(text)

    async def send_private(
        self, user_id: int, text: str, buttons: Sequence[WordButton] = ()
    ) -> bool:
        if user_id in self.unreachable:
            return False
        self.private.append((user_id, text, list(buttons)))
        return True

    def private_texts(self, user_id: int) -> list[str]:
        return [text for to, text, _ in self.private if to == user_id]

    def word_buttons(self, user_id: int) -> list[WordButton]:
        """Return the buttons of the newest secret-word question the user got."""
        return next(
            buttons
            for to, _, buttons in reversed(self.private)
            if to == user_id and buttons
        )


class TimerGate:
    """Stands in for ``asyncio.sleep``, so the guess time ends when a test says so."""

    def __init__(self) -> None:
        self.waits: list[float] = []
        self._expired = asyncio.Event()

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        await self._expired.wait()

    async def expire(self) -> None:
        """End the guess time and wait for the timers to finish their work."""
        self._expired.set()
        await asyncio.gather(*running_guess_timers(), return_exceptions=True)
        self._expired.clear()


def running_guess_timers() -> list[asyncio.Task[Any]]:
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith("guess-timer") and not task.done()
    ]


class FakeSession(BaseSession):
    """A Telegram session that records each request and answers it at once."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[TelegramMethod[Any]] = []
        # The chats that have not started the bot, so it cannot message them
        self.blocked: set[int] = set()
        self._message_ids = count(1000)

    async def close(self) -> None:
        pass

    async def make_request(
        self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None
    ) -> Any:
        self.requests.append(method)
        if isinstance(method, GetMe):
            return BotFullInfo(
                id=bot.id,
                is_bot=True,
                first_name="Hidden Word",
                username=BOT_USERNAME,
                can_join_groups=True,
                can_read_all_group_messages=False,
                supports_guest_queries=False,
                supports_inline_queries=False,
                needs_inline_query_location=False,
                can_connect_to_business=False,
                has_main_web_app=False,
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
                has_topic_sidebar=False,
                can_manage_bots=False,
                supports_join_request_queries=False,
            )
        if isinstance(method, SendMessage):
            if method.chat_id is None:
                raise TypeError("SendMessage needs a chat_id")
            if method.chat_id in self.blocked:
                raise TelegramForbiddenError(
                    method=method,
                    message="Forbidden: bot can't initiate conversation with a user",
                )
            return Message(
                message_id=next(self._message_ids),
                date=datetime.now(UTC),
                chat=Chat(id=int(method.chat_id), type="private"),
                text=method.text,
            )
        return True

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ) -> AsyncGenerator[bytes]:
        yield b""


def make_bot(session: FakeSession) -> Bot:
    return Bot(
        "42:TEST",
        session=session,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )


def telegram_user(user_id: int, name: str, *, is_bot: bool = False) -> User:
    return User(id=user_id, is_bot=is_bot, first_name=name)


class FakeTelegram:
    """Feeds updates to a dispatcher and reads back what the bot sent."""

    def __init__(self, bot: Bot, dispatcher: Dispatcher, session: FakeSession) -> None:
        self.bot = bot
        self.dispatcher = dispatcher
        self.session = session
        self._ids = count(1)

    async def group(self, user: User, text: str, chat_id: int = GROUP_CHAT_ID) -> None:
        """Deliver ``text`` as a message ``user`` sent in the group chat."""
        await self._message(user, text, Chat(id=chat_id, type="supergroup"))

    async def private(self, user: User, text: str | None) -> None:
        """Deliver ``text`` as a message ``user`` sent in their private chat."""
        await self._message(user, text, Chat(id=user.id, type="private"))

    async def tap(self, user: User, callback_data: str) -> None:
        """Deliver a tap by ``user`` on a button in their private chat."""
        await self.dispatcher.feed_update(
            self.bot,
            Update(
                update_id=next(self._ids),
                callback_query=CallbackQuery(
                    id=str(next(self._ids)),
                    from_user=user,
                    chat_instance="private",
                    data=callback_data,
                    message=Message(
                        message_id=next(self._ids),
                        date=datetime.now(UTC),
                        chat=Chat(id=user.id, type="private"),
                        text="Pick a word",
                    ),
                ),
            ),
        )

    async def _message(self, user: User, text: str | None, chat: Chat) -> None:
        await self.dispatcher.feed_update(
            self.bot,
            Update(
                update_id=next(self._ids),
                message=Message(
                    message_id=next(self._ids),
                    date=datetime.now(UTC),
                    chat=chat,
                    from_user=user,
                    text=text,
                ),
            ),
        )

    def sent_to(self, chat_id: int) -> list[SendMessage]:
        return [
            request
            for request in self.session.requests
            if isinstance(request, SendMessage) and request.chat_id == chat_id
        ]

    def texts_to(self, chat_id: int) -> list[str]:
        return [request.text for request in self.sent_to(chat_id)]

    def word_buttons(self, user_id: int) -> list[str]:
        """Return what each button of the user's newest word question sends back."""
        for request in reversed(self.sent_to(user_id)):
            keyboard = getattr(request.reply_markup, "inline_keyboard", None)
            if keyboard:
                return [row[0].callback_data for row in keyboard]
        raise LookupError(f"User {user_id} was not sent any buttons")

    def forget(self) -> None:
        """Drop the requests recorded so far."""
        self.session.requests.clear()
