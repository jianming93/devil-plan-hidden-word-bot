"""Starts the Telegram bot.

Run it with ``make run``. It needs ``BOT_TOKEN`` in the environment or in
``.env``, and the word vectors that ``make download-vectors`` fetches.
"""

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import (
    BotCommand,
    BotCommandScopeAllGroupChats,
    BotCommandScopeAllPrivateChats,
)
from bot import messages
from bot.config import BotSettings
from bot.handlers import game, lobby, private
from bot.notifier import TelegramNotifier
from bot.service import GameService
from db.repository import Repository
from engine.enums import SimilarityMode
from inference.factory import get_similarity_model

logger = logging.getLogger(__name__)


def build_dispatcher(service: GameService) -> Dispatcher:
    """Return a dispatcher with every handler, each of which is given ``service``."""
    dispatcher = Dispatcher()
    dispatcher["service"] = service
    dispatcher.include_routers(
        lobby.build_router(), game.build_router(), private.build_router()
    )
    return dispatcher


async def set_command_menus(bot: Bot) -> None:
    """Fill the command menu Telegram shows in groups and in the private chat."""
    for commands, scope in (
        (messages.GROUP_COMMANDS, BotCommandScopeAllGroupChats()),
        (messages.PRIVATE_COMMANDS, BotCommandScopeAllPrivateChats()),
    ):
        await bot.set_my_commands(
            [
                BotCommand(command=command, description=description)
                for command, description in commands
            ],
            scope=scope,
        )


async def run() -> None:
    settings = BotSettings()
    # The vectors take a while to load, so they are loaded before the first
    # update and not during a player's first prompt
    logger.info("Loading the word vectors")
    await asyncio.to_thread(get_similarity_model, SimilarityMode.WORD2VEC)
    repository = await Repository.open(settings.database_path)
    bot = Bot(
        settings.bot_token.get_secret_value(),
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    service = GameService(
        repository, TelegramNotifier(bot), guess_seconds=settings.guess_seconds
    )
    try:
        await set_command_menus(bot)
        # Games that were running when the bot stopped carry on from the log
        await service.resume()
        logger.info("The bot is running")
        await build_dispatcher(service).start_polling(bot)
    finally:
        await service.shutdown()
        await repository.close()
        await bot.session.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    asyncio.run(run())
