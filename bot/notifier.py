"""Sends the service's messages through Telegram."""

import asyncio
import logging
from collections.abc import Sequence

from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramForbiddenError,
    TelegramRetryAfter,
)
from aiogram.filters.callback_data import CallbackData
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot.models import WordButton

logger = logging.getLogger(__name__)

# The longest text Telegram takes in one message
MESSAGE_LIMIT = 4096


class WordPick(CallbackData, prefix="pick"):
    """What a secret-word button sends back when a player taps it.

    It carries the word's place in the player's dealt words, not the word,
    because Telegram allows a button only 64 bytes.
    """

    session_id: int
    round_number: int
    index: int


def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split ``text`` between lines into pieces Telegram accepts.

    Every line of the bot's texts closes the tags it opens, so a piece never
    ends inside one.
    """
    pieces: list[str] = []
    current = ""
    for line in text.split("\n"):
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            pieces.append(current)
        current = line
    pieces.append(current)
    return pieces


class TelegramNotifier:
    """Sends to group chats and to players' private chats.

    A message that cannot be sent is logged and given up on. The game is
    already saved by then, and it must keep going.
    """

    def __init__(self, bot: Bot) -> None:
        self._bot = bot

    async def send_group(self, chat_id: int, text: str) -> None:
        await self._send(chat_id, text, None)

    async def send_private(
        self, user_id: int, text: str, buttons: Sequence[WordButton] = ()
    ) -> bool:
        keyboard = (
            InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text=button.label,
                            callback_data=WordPick(
                                session_id=button.session_id,
                                round_number=button.round_number,
                                index=button.index,
                            ).pack(),
                        )
                    ]
                    for button in buttons
                ]
            )
            if buttons
            else None
        )
        return await self._send(user_id, text, keyboard)

    async def _send(
        self, chat_id: int, text: str, keyboard: InlineKeyboardMarkup | None
    ) -> bool:
        pieces = split_message(text)
        for piece in pieces[:-1]:
            if not await self._send_piece(chat_id, piece, None):
                return False
        # The buttons belong under the end of the text
        return await self._send_piece(chat_id, pieces[-1], keyboard)

    async def _send_piece(
        self, chat_id: int, text: str, keyboard: InlineKeyboardMarkup | None
    ) -> bool:
        try:
            try:
                await self._bot.send_message(chat_id, text, reply_markup=keyboard)
            except TelegramRetryAfter as error:
                # Telegram asks for a pause when a chat gets too many messages
                await asyncio.sleep(error.retry_after)
                await self._bot.send_message(chat_id, text, reply_markup=keyboard)
        except TelegramForbiddenError:
            # The user has not started the bot, or has blocked it
            logger.info("Telegram does not allow messages to chat %s", chat_id)
            return False
        except TelegramAPIError:
            logger.exception("Could not send a message to chat %s", chat_id)
            return False
        return True
