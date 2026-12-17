"""Group commands for opening, joining, starting and stopping a game."""

from aiogram import F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from bot import messages
from bot.handlers.common import respond, sender
from bot.service import GameService

GROUP_CHATS = {ChatType.GROUP, ChatType.SUPERGROUP}


async def show_help(message: Message) -> None:
    await message.answer(messages.GROUP_HELP)


async def new_game(
    message: Message, command: CommandObject, service: GameService
) -> None:
    player = await sender(message)
    if player is None:
        return
    rounds = None
    if command.args:
        if not command.args.strip().isdecimal():
            await message.reply(messages.NEWGAME_USAGE)
            return
        rounds = int(command.args)
    await respond(message, service.new_game(message.chat.id, player, rounds))


async def join(message: Message, service: GameService) -> None:
    player = await sender(message)
    if player is not None:
        await respond(message, service.join(message.chat.id, player))


async def leave(message: Message, service: GameService) -> None:
    player = await sender(message)
    if player is not None:
        await respond(message, service.leave(message.chat.id, player.user_id))


async def start_game(message: Message, service: GameService) -> None:
    player = await sender(message)
    if player is not None:
        await respond(message, service.start_game(message.chat.id, player.user_id))


async def cancel_game(message: Message, service: GameService) -> None:
    player = await sender(message)
    if player is not None:
        await respond(message, service.cancel_game(message.chat.id, player.user_id))


def build_router() -> Router:
    router = Router(name="lobby")
    router.message.filter(F.chat.type.in_(GROUP_CHATS))
    router.message.register(show_help, Command("start", "help"))
    router.message.register(new_game, Command("newgame"))
    router.message.register(join, Command("join"))
    router.message.register(leave, Command("leave"))
    router.message.register(start_game, Command("startgame"))
    router.message.register(cancel_game, Command("cancelgame"))
    return router
