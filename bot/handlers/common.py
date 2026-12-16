"""What the handlers share."""

from collections.abc import Awaitable

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot import messages
from bot.models import Player
from bot.notifier import split_message
from bot.service import GameError, PrivateChatRequired


async def sender(message: Message) -> Player | None:
    """Return who sent ``message`` as a player, or tell them why they can't play.

    A message an admin sends anonymously comes from a bot account that stands
    in for the group, so there is no player to act for.
    """
    user = message.from_user
    if user is None or user.is_bot:
        await message.reply(messages.ANONYMOUS_SENDER)
        return None
    return Player(user_id=user.id, display_name=user.full_name)


async def respond(message: Message, action: Awaitable[str | None]) -> None:
    """Run one service call and reply to ``message`` with its text or its refusal."""
    try:
        text = await action
    except PrivateChatRequired as error:
        await message.reply(str(error), reply_markup=await _open_bot_button(message))
    except GameError as error:
        await message.reply(str(error))
    else:
        for piece in split_message(text) if text else []:
            await message.answer(piece)


async def _open_bot_button(message: Message) -> InlineKeyboardMarkup | None:
    """Return a button that opens the private chat with the bot."""
    if message.bot is None:
        return None
    me = await message.bot.me()
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Open a private chat with me",
                    url=f"https://t.me/{me.username}?start=join",
                )
            ]
        ]
    )
