"""The private chat, where secret words are picked and guesses are sent."""

from contextlib import suppress

from aiogram import F, Router
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, Message

from bot import messages
from bot.handlers.common import respond
from bot.notifier import WordPick
from bot.service import GameError, GameService


async def start(message: Message, service: GameService) -> None:
    await message.answer(messages.PRIVATE_HELP)
    # A player who could not be messaged earlier gets their question now
    if message.from_user is not None:
        await service.resend_pending(message.from_user.id)


async def show_help(message: Message) -> None:
    await message.answer(messages.PRIVATE_HELP)


async def group_command(message: Message) -> None:
    await message.answer(messages.GROUP_ONLY)


async def pick_word(
    callback: CallbackQuery, callback_data: WordPick, service: GameService
) -> None:
    try:
        word = await service.select_secret_word(
            callback.from_user.id,
            callback_data.session_id,
            callback_data.round_number,
            callback_data.index,
        )
    except GameError as error:
        await callback.answer(str(error), show_alert=True)
        return
    await callback.answer()
    if isinstance(callback.message, Message):
        # Replacing the text also removes the buttons. The word is saved
        # whether or not Telegram still lets the message be edited.
        with suppress(TelegramAPIError):
            await callback.message.edit_text(
                messages.word_picked(word, callback_data.round_number)
            )


async def guess(message: Message, service: GameService) -> None:
    if message.from_user is not None and message.text is not None:
        await respond(message, service.guess(message.from_user.id, message.text))


def build_router() -> Router:
    router = Router(name="private")
    router.message.filter(F.chat.type == ChatType.PRIVATE)
    router.message.register(start, CommandStart())
    router.message.register(show_help, Command("help"))
    router.message.register(group_command, F.text.startswith("/"))
    router.message.register(guess, F.text)
    router.callback_query.register(pick_word, WordPick.filter())
    return router
