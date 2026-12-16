"""Group commands for playing a game and reading how it is going."""

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from bot import messages
from bot.handlers.common import respond, sender
from bot.handlers.lobby import GROUP_CHATS
from bot.service import GameService


async def prompt(
    message: Message, command: CommandObject, service: GameService
) -> None:
    player = await sender(message)
    if player is None:
        return
    if not command.args:
        await message.reply(messages.PROMPT_USAGE)
        return
    await respond(
        message, service.prompt(message.chat.id, player.user_id, command.args)
    )


async def status(message: Message, service: GameService) -> None:
    await respond(message, service.status_text(message.chat.id))


async def scores(message: Message, service: GameService) -> None:
    await respond(message, service.scores_text(message.chat.id))


async def history(
    message: Message, command: CommandObject, service: GameService
) -> None:
    round_number = None
    if command.args:
        if not command.args.strip().isdecimal():
            await message.reply(messages.HISTORY_USAGE)
            return
        round_number = int(command.args)
    await respond(message, service.history_text(message.chat.id, round_number))


async def restore_round(
    message: Message, command: CommandObject, service: GameService
) -> None:
    player = await sender(message)
    if player is None:
        return
    if not command.args or not command.args.strip().isdecimal():
        await message.reply(messages.RESTORE_USAGE)
        return
    await respond(
        message,
        service.restore_round(message.chat.id, player.user_id, int(command.args)),
    )


def build_router() -> Router:
    router = Router(name="game")
    router.message.filter(F.chat.type.in_(GROUP_CHATS))
    router.message.register(prompt, Command("prompt"))
    router.message.register(status, Command("status"))
    router.message.register(scores, Command("scores"))
    router.message.register(history, Command("history"))
    router.message.register(restore_round, Command("restoreround"))
    return router
