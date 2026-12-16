"""Runs the games for the bot.

Every action follows the same path: load the newest snapshot of the game, make
one engine call, log the action with the new snapshot, then tell the players.
Nothing about a game is kept in memory between actions except its guess timer,
so a restart picks every game up where it was.
"""

import asyncio
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

from db.repository import Repository
from engine import core
from engine.enums import GameStatus, SimilarityMode
from engine.models import GameSettings, GameState
from inference.base import UnknownWordError

from bot import messages, views
from bot.models import (
    EventAction,
    GameEvent,
    Player,
    Session,
    SessionState,
    WordButton,
)

logger = logging.getLogger(__name__)

MIN_PLAYERS = 2
MAX_ROUNDS = 10
# Longer than any word, and short enough to show in a message
MAX_WORD_LENGTH = 64

# The statuses the bot moves the game out of itself, with no player action
_AUTOMATIC_STATUSES = (
    GameStatus.GAME_RANDOMIZING_PLAYER_ORDER,
    GameStatus.GAME_SCORING,
    GameStatus.GAME_FINALIZING,
)


class GameError(Exception):
    """What a player asked for cannot be done. The message is shown to them."""


class PrivateChatRequired(GameError):
    """The player has to start a private chat with the bot first."""


class Notifier(Protocol):
    """How the service reaches the players. Sending never raises."""

    async def send_group(self, chat_id: int, text: str) -> None:
        """Post ``text`` in the group chat."""
        ...

    async def send_private(
        self, user_id: int, text: str, buttons: Sequence[WordButton] = ()
    ) -> bool:
        """Send ``text`` to one player in private, with a button for each word.

        Returns False when Telegram does not let the bot message that player.
        """
        ...


class GameService:
    def __init__(
        self,
        repository: Repository,
        notifier: Notifier,
        *,
        guess_seconds: int = 60,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self._repository = repository
        self._notifier = notifier
        self._guess_seconds = guess_seconds
        self._sleep = sleep
        # One lock per group chat covers load, engine call and save, because
        # private guesses and the guess timer can arrive at the same moment
        self._locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        # The running guess timer of each group chat
        self._timers: dict[int, asyncio.Task[None]] = {}

    # Lobby

    async def new_game(
        self, chat_id: int, host: Player, rounds: int | None = None
    ) -> None:
        """Open a lobby in the chat with ``host`` as its first player."""
        if rounds is not None and not 1 <= rounds <= MAX_ROUNDS:
            raise GameError(messages.rounds_out_of_range(MAX_ROUNDS))
        chosen: dict[str, Any] = {} if rounds is None else {"total_rounds": rounds}
        settings = GameSettings.model_validate(
            {
                **chosen,
                "similarity_mode": SimilarityMode.WORD2VEC,
                "duration_for_guessing": self._guess_seconds,
            }
        )
        async with self._locks[chat_id]:
            if await self._repository.open_session(chat_id) is not None:
                raise GameError(messages.SESSION_ALREADY_OPEN)
            await self._require_free(host)
            await self._require_private_chat(host)
            session = await self._repository.create_session(chat_id, host, settings)
            if session is None:
                raise GameError(messages.BUSY_ELSEWHERE)
            await self._notifier.send_group(chat_id, messages.lobby_opened(session))

    async def join(self, chat_id: int, player: Player) -> None:
        async with self._locks[chat_id]:
            session = await self._repository.open_session(chat_id)
            if session is None:
                raise GameError(messages.NO_LOBBY)
            if session.state is not SessionState.LOBBY:
                raise GameError(messages.JOIN_TOO_LATE)
            if session.player(player.user_id) is not None:
                raise GameError(messages.ALREADY_JOINED)
            await self._require_free(player)
            await self._require_private_chat(player)
            if not await self._repository.add_player(session.id, player):
                raise GameError(messages.BUSY_ELSEWHERE)
            session = await self._reload(session)
            await self._notifier.send_group(
                chat_id, messages.player_joined(session, player)
            )

    async def leave(self, chat_id: int, user_id: int) -> None:
        async with self._locks[chat_id]:
            session = await self._repository.open_session(chat_id)
            if session is None:
                raise GameError(messages.NO_LOBBY)
            player = session.player(user_id)
            if player is None:
                raise GameError(messages.NOT_IN_LOBBY)
            if session.state is not SessionState.LOBBY:
                raise GameError(messages.LEAVE_TOO_LATE)
            if session.host_user_id == user_id:
                raise GameError(messages.HOST_CANNOT_LEAVE)
            await self._repository.remove_player(session.id, user_id)
            session = await self._reload(session)
            await self._notifier.send_group(
                chat_id, messages.player_left(session, player)
            )

    async def start_game(self, chat_id: int, user_id: int) -> None:
        """Deal the secret words and ask every player to pick their first one."""
        async with self._locks[chat_id]:
            session = await self._repository.open_session(chat_id)
            if session is None:
                raise GameError(messages.NO_LOBBY)
            if session.state is not SessionState.LOBBY:
                raise GameError(messages.ALREADY_STARTED)
            self._require_host(session, user_id)
            if len(session.players) < MIN_PLAYERS:
                raise GameError(messages.too_few_players(MIN_PLAYERS))
            player_ids = [player.player_id for player in session.players]
            try:
                state = await asyncio.to_thread(
                    core.setup_game, session.settings, player_ids
                )
            except ValueError as error:
                # The word pool is too small for this many players and rounds
                raise GameError(messages.SETUP_FAILED) from error
            await self._repository.start_game(
                session.id,
                state,
                {"players": player_ids, "total_rounds": state.total_rounds},
            )
            session = await self._reload(session)
            await self._notifier.send_group(
                chat_id, messages.game_started(session, state)
            )
            await self._request_secret_words(session, state)

    async def cancel_game(self, chat_id: int, user_id: int) -> None:
        """Stop the chat's game, or close its lobby."""
        async with self._locks[chat_id]:
            session = await self._repository.open_session(chat_id)
            if session is None:
                raise GameError(messages.NO_SESSION)
            self._require_host(session, user_id)
            if session.state is SessionState.LOBBY:
                await self._repository.end_session(session.id)
                await self._notifier.send_group(chat_id, messages.LOBBY_CLOSED)
                return
            state = await self._state(session)
            self._cancel_timer(chat_id)
            await asyncio.to_thread(core.cancel_game, state)
            await self._repository.append_event(
                state,
                action=EventAction.CANCEL,
                round_number=state.current_round,
                actor_id=str(user_id),
                ends_session=True,
            )
            await self._notifier.send_group(
                chat_id, messages.game_cancelled(session, state)
            )

    # Player actions

    async def select_secret_word(
        self, user_id: int, session_id: int, round_number: int, index: int
    ) -> str:
        """Hide the word at ``index`` of the player's dealt words for this round.

        The session and the round come from the button the player tapped, so
        a button from an earlier round or an earlier game is turned down.
        Returns the word.
        """
        session = await self._repository.get_session(session_id)
        if session is None:
            raise GameError(messages.STALE_BUTTON)
        async with self._locks[session.chat_id]:
            session = await self._reload(session)
            if (
                session.state is not SessionState.PLAYING
                or session.player(user_id) is None
            ):
                raise GameError(messages.STALE_BUTTON)
            state = await self._state(session)
            player_id = str(user_id)
            player = next(
                player for player in state.players if player.player_id == player_id
            )
            if (
                state.status is not GameStatus.GAME_SELECTING_SECRET_WORDS
                or state.current_round != round_number
                or index not in views.unused_word_indexes(player)
            ):
                raise GameError(messages.STALE_BUTTON)
            if player.current_secret_word:
                raise GameError(messages.WORD_ALREADY_PICKED)
            word = player.secret_words[index]
            await asyncio.to_thread(core.select_secret_words, state, player_id, word)
            await self._repository.append_event(
                state,
                action=EventAction.SELECT_SECRET_WORD,
                round_number=round_number,
                actor_id=player_id,
                payload={"word": word},
            )
            await self._continue(session, state, [])
            return word

    async def prompt(self, chat_id: int, user_id: int, word: str) -> None:
        """Give one prompt word for the current prompter's secret word."""
        word = word.strip().lower()
        if not word or len(word.split()) != 1 or len(word) > MAX_WORD_LENGTH:
            raise GameError(messages.PROMPT_USAGE)
        async with self._locks[chat_id]:
            session, state = await self._game_in_chat(chat_id)
            if state.status is not GameStatus.GAME_PROMPTING:
                raise GameError(messages.NOT_PROMPTING)
            prompter_id = views.current_prompter(state).player_id
            if prompter_id != str(user_id):
                raise GameError(messages.not_your_turn(session, prompter_id))
            given_before = len(views.prompts_in_progress(state))
            try:
                await asyncio.to_thread(core.prompting_words, state, prompter_id, word)
            except UnknownWordError as error:
                raise GameError(messages.unknown_word(word)) from error
            given = views.prompts_in_progress(state)
            # The engine adds a hint of its own after the last allowed prompt
            auto_hint = given[-1] if len(given) - given_before == 2 else None
            guessing = state.status is GameStatus.GAME_GUESSING
            await self._repository.append_event(
                state,
                action=EventAction.PROMPT,
                round_number=state.current_round,
                actor_id=prompter_id,
                payload={
                    "word": word,
                    "attempt": views.attempt_number(state),
                    "passed": guessing and auto_hint is None,
                    "auto_hint": auto_hint,
                },
            )
            result = messages.prompt_result(
                session, state, word, auto_hint, self._scored_prompts(state)
            )
            if guessing:
                await self._open_guessing(session, state, [result])
            else:
                await self._notifier.send_group(chat_id, result)

    async def guess(self, user_id: int, text: str) -> str:
        """Take a guess a player sent in private. Returns the reply to them."""
        word = text.strip()
        session = await self._repository.active_session_for_user(user_id)
        if session is None:
            raise GameError(messages.NOT_IN_GAME)
        async with self._locks[session.chat_id]:
            session = await self._reload(session)
            if session.state is SessionState.ENDED:
                raise GameError(messages.NOT_IN_GAME)
            if session.state is SessionState.LOBBY:
                raise GameError(messages.WAITING_FOR_START)
            state = await self._state(session)
            player_id = str(user_id)
            if state.status is not GameStatus.GAME_GUESSING:
                raise GameError(messages.NOTHING_TO_GUESS)
            prompter_id = views.current_prompter(state).player_id
            if player_id == prompter_id:
                raise GameError(messages.PROMPTER_CANNOT_GUESS)
            if player_id not in views.missing_guesser_ids(state):
                raise GameError(messages.ALREADY_GUESSED)
            if not word or len(word.split()) != 1 or len(word) > MAX_WORD_LENGTH:
                raise GameError(messages.GUESS_ONE_WORD)
            await self._guess(state, player_id, word, EventAction.GUESS)
            await self._continue(session, state, [])
            return messages.guess_received(word)

    async def restore_round(
        self, chat_id: int, user_id: int, round_number: int
    ) -> None:
        """Rewind the chat's game to the start of ``round_number``."""
        async with self._locks[chat_id]:
            session, state = await self._game_in_chat(chat_id)
            self._require_host(session, user_id)
            if not 1 <= round_number <= state.current_round:
                raise GameError(messages.round_out_of_range(state.current_round))
            self._cancel_timer(chat_id)
            state = await self._repository.restore_round(
                state.game_id, round_number, actor_id=str(user_id)
            )
            await self._notifier.send_group(
                chat_id, messages.round_restored(session, state)
            )
            await self._request_secret_words(session, state)

    async def resend_pending(self, user_id: int) -> None:
        """Send a player again whatever the bot is waiting for from them."""
        session = await self._repository.active_session_for_user(user_id)
        if session is None:
            return
        async with self._locks[session.chat_id]:
            session = await self._reload(session)
            if session.state is not SessionState.PLAYING:
                return
            state = await self._state(session)
            player_id = str(user_id)
            picking = state.status is GameStatus.GAME_SELECTING_SECRET_WORDS
            guessing = state.status is GameStatus.GAME_GUESSING
            if picking and player_id in views.unpicked_player_ids(state):
                await self._send_word_choices(session, state, player_id)
            elif guessing and player_id in views.missing_guesser_ids(state):
                await self._notifier.send_private(
                    user_id,
                    messages.guess_request(session, state, self._scored_prompts(state)),
                )

    # What the group can read at any time

    async def status_text(self, chat_id: int) -> str:
        session = await self._repository.open_session(chat_id)
        if session is None:
            raise GameError(messages.NO_SESSION)
        if session.state is SessionState.LOBBY:
            return messages.lobby_status(session)
        state = await self._state(session)
        return messages.status(session, state, self._scored_prompts(state))

    async def scores_text(self, chat_id: int) -> str:
        session = await self._newest_game(chat_id)
        return messages.scores(session, await self._state(session))

    async def history_text(self, chat_id: int, round_number: int | None = None) -> str:
        """Describe one round from the game log. The default is the current round."""
        session = await self._newest_game(chat_id)
        state = await self._state(session)
        chosen = state.current_round if round_number is None else round_number
        if not 1 <= chosen <= state.current_round:
            raise GameError(messages.round_out_of_range(state.current_round))
        events = await self._repository.round_events(state.game_id, chosen)
        return messages.round_trace(
            session, chosen, events, self._history_prompt_scores(state, chosen, events)
        )

    # Starting and stopping with the bot process

    async def resume(self) -> None:
        """Pick every running game back up after a restart.

        A step the bot takes itself may not have been taken before it stopped,
        and no guess timer is running any more.
        """
        for session in await self._repository.playing_sessions():
            try:
                async with self._locks[session.chat_id]:
                    state = await self._state(session)
                    if state.status in _AUTOMATIC_STATUSES:
                        await self._continue(session, state, [messages.RESUMED])
                    elif state.status is GameStatus.GAME_GUESSING:
                        await self._open_guessing(session, state, [messages.RESUMED])
            except Exception:
                logger.exception(
                    "Could not resume the game in chat %s", session.chat_id
                )

    async def shutdown(self) -> None:
        """Stop every guess timer. The games stay as they are in the database."""
        timers = list(self._timers.values())
        self._timers.clear()
        for timer in timers:
            timer.cancel()
        await asyncio.gather(*timers, return_exceptions=True)

    # Steps the bot takes itself

    async def _continue(
        self, session: Session, state: GameState, parts: list[str]
    ) -> None:
        """Take every step that needs no player, then tell the group in one message.

        ``parts`` holds what the caller already has to say, and each step adds
        to it.
        """
        round_before = state.current_round
        if state.status is not GameStatus.GAME_GUESSING:
            self._cancel_timer(session.chat_id)
        while state.status in _AUTOMATIC_STATUSES:
            if state.status is GameStatus.GAME_RANDOMIZING_PLAYER_ORDER:
                await self._randomize(session, state, parts)
            elif state.status is GameStatus.GAME_SCORING:
                await self._score(session, state, parts)
            else:
                await self._finalize(session, state, parts)
        if parts:
            await self._notifier.send_group(session.chat_id, "\n\n".join(parts))
        if (
            state.status is GameStatus.GAME_SELECTING_SECRET_WORDS
            and state.current_round != round_before
        ):
            await self._request_secret_words(session, state)

    async def _randomize(
        self, session: Session, state: GameState, parts: list[str]
    ) -> None:
        await asyncio.to_thread(core.randomizing_player_order, state)
        order = [player.player_id for player in state.players]
        await self._repository.append_event(
            state,
            action=EventAction.RANDOMIZE_ORDER,
            round_number=state.current_round,
            payload={"order": order},
        )
        parts.append(messages.order_drawn(session, order))
        parts.append(messages.prompter_turn(session, state))

    async def _score(
        self, session: Session, state: GameState, parts: list[str]
    ) -> None:
        round_number = state.current_round
        prompter_id = views.current_prompter(state).player_id
        play = views.current_play(state)
        if play is None or not play.attempts:
            raise LookupError("There is no guess attempt to score")
        attempt = play.attempts[-1]
        await asyncio.to_thread(core.scoring_players, state)
        # Only guessers who got the word are paid, unless nobody did
        anyone_correct = any(
            guess.player_id in attempt.points for guess in attempt.guesses
        )
        payload = {
            "prompter_id": prompter_id,
            "attempt": len(play.attempts),
            "guesses": [guess.model_dump() for guess in attempt.guesses],
            "points": attempt.points,
            "secret_word": play.secret_word,
            # The word stays hidden while the prompter still has attempts left
            "play_finished": anyone_correct
            or len(play.attempts) >= state.game_settings.max_guess_attempts,
        }
        await self._repository.append_event(
            state,
            action=EventAction.SCORE,
            round_number=round_number,
            payload=payload,
        )
        parts.append(messages.attempt_result(session, payload))
        if state.status is GameStatus.GAME_PROMPTING:
            parts.append(messages.prompter_turn(session, state))
        elif state.status is GameStatus.GAME_SELECTING_SECRET_WORDS:
            parts.append(messages.round_started(session, state))

    async def _finalize(
        self, session: Session, state: GameState, parts: list[str]
    ) -> None:
        await asyncio.to_thread(core.finalizing_game, state)
        await self._repository.append_event(
            state,
            action=EventAction.FINALIZE,
            round_number=state.current_round,
            payload={"rankings": [ranking.model_dump() for ranking in state.rankings]},
            ends_session=True,
        )
        parts.append(messages.final_ranking(session, state.rankings))

    async def _request_secret_words(self, session: Session, state: GameState) -> None:
        """Send every player who has not picked this round their word buttons."""
        unreachable = [
            player_id
            for player_id in views.unpicked_player_ids(state)
            if not await self._send_word_choices(session, state, player_id)
        ]
        if unreachable:
            await self._notifier.send_group(
                session.chat_id, messages.cannot_message(session, unreachable)
            )

    async def _send_word_choices(
        self, session: Session, state: GameState, player_id: str
    ) -> bool:
        player = next(
            player for player in state.players if player.player_id == player_id
        )
        buttons = [
            WordButton(
                label=player.secret_words[index],
                session_id=session.id,
                round_number=state.current_round,
                index=index,
            )
            for index in views.unused_word_indexes(player)
        ]
        return await self._notifier.send_private(
            int(player_id), messages.pick_secret_word(state), buttons
        )

    # Guessing

    async def _open_guessing(
        self, session: Session, state: GameState, parts: list[str]
    ) -> None:
        """Ask every guesser who has not answered for a guess, and start the timer."""
        attempts = self._scored_prompts(state)
        parts.append(messages.guessing_open(session, state, attempts))
        await self._notifier.send_group(session.chat_id, "\n\n".join(parts))
        request = messages.guess_request(session, state, attempts)
        unreachable = [
            player_id
            for player_id in views.missing_guesser_ids(state)
            if not await self._notifier.send_private(int(player_id), request)
        ]
        if unreachable:
            await self._notifier.send_group(
                session.chat_id, messages.cannot_message(session, unreachable)
            )
        self._cancel_timer(session.chat_id)
        self._timers[session.chat_id] = asyncio.create_task(
            self._guess_timer(
                session.chat_id,
                _attempt_key(state),
                state.game_settings.duration_for_guessing,
            ),
            name=f"guess-timer-{session.chat_id}",
        )

    async def _guess(
        self, state: GameState, player_id: str, word: str, action: EventAction
    ) -> None:
        prompter_id = views.current_prompter(state).player_id
        await asyncio.to_thread(core.guessing_words, state, player_id, word)
        await self._repository.append_event(
            state,
            action=action,
            round_number=state.current_round,
            actor_id=player_id,
            payload={
                "prompter_id": prompter_id,
                "attempt": views.attempt_number(state),
                "word": word,
            },
        )

    async def _guess_timer(
        self, chat_id: int, attempt_key: tuple[str, int, str, int], seconds: float
    ) -> None:
        """Wait out the guessing time, then answer for everyone who has not."""
        try:
            await self._sleep(seconds)
            async with self._locks[chat_id]:
                if self._timers.get(chat_id) is asyncio.current_task():
                    del self._timers[chat_id]
                await self._time_out_guesses(chat_id, attempt_key)
        except Exception:
            logger.exception("The guess timer failed in chat %s", chat_id)

    async def _time_out_guesses(
        self, chat_id: int, attempt_key: tuple[str, int, str, int]
    ) -> None:
        session = await self._repository.open_session(chat_id)
        if session is None or session.state is not SessionState.PLAYING:
            return
        state = await self._state(session)
        # The timer may be for an attempt that has since been scored or rewound
        if (
            state.status is not GameStatus.GAME_GUESSING
            or _attempt_key(state) != attempt_key
        ):
            return
        missing = views.missing_guesser_ids(state)
        for player_id in missing:
            # An empty guess never matches a secret word
            await self._guess(state, player_id, "", EventAction.GUESS_TIMEOUT)
        await self._continue(session, state, [messages.time_up(session, missing)])

    def _cancel_timer(self, chat_id: int) -> None:
        timer = self._timers.pop(chat_id, None)
        # The timer itself gets here when it scores the attempt it timed out
        if timer is not None and timer is not asyncio.current_task():
            timer.cancel()

    # Loading and checking

    async def _reload(self, session: Session) -> Session:
        reloaded = await self._repository.get_session(session.id)
        if reloaded is None:
            raise LookupError(f"Session {session.id} is gone")
        return reloaded

    def _closeness(self, state: GameState, word: str, secret_word: str) -> float:
        """Return how close ``word`` is to ``secret_word`` under the game's metric."""
        model = core.get_similarity_model(state.game_settings.similarity_mode)
        return model.compute_similarity_score(
            word, secret_word, state.game_settings.similarity_metric
        )

    def _scored_prompts(self, state: GameState) -> list[list[tuple[str, float]]]:
        """Return the prompts for the current secret word, each with its score."""
        secret_word = views.current_prompter(state).current_secret_word
        if not secret_word:
            return []
        return [
            [(word, self._closeness(state, word, secret_word)) for word in prompts]
            for prompts in views.prompts_by_attempt(state)
        ]

    def _history_prompt_scores(
        self, state: GameState, round_number: int, events: Sequence[GameEvent]
    ) -> dict[int, tuple[float, float | None]]:
        """Score each live prompt in one round, without showing the secret word."""
        record = next(
            (item for item in state.rounds if item.round_number == round_number),
            None,
        )
        if record is None:
            return {}
        secrets = {play.prompter_id: play.secret_word for play in record.plays}
        scores: dict[int, tuple[float, float | None]] = {}
        for event in events:
            if event.superseded or event.action is not EventAction.PROMPT:
                continue
            secret_word = secrets.get(event.actor_id or "")
            if not secret_word:
                continue
            hint = event.payload.get("auto_hint")
            scores[event.seq] = (
                self._closeness(state, event.payload["word"], secret_word),
                self._closeness(state, hint, secret_word) if hint else None,
            )
        return scores

    async def _state(self, session: Session) -> GameState:
        state = (
            await self._repository.latest_state(session.game_id)
            if session.game_id is not None
            else None
        )
        if state is None:
            raise LookupError(f"Session {session.id} has no game")
        return state

    async def _game_in_chat(self, chat_id: int) -> tuple[Session, GameState]:
        """Return the chat's running game, or tell the player there is none."""
        session = await self._repository.open_session(chat_id)
        if session is None:
            raise GameError(messages.NO_SESSION)
        if session.state is SessionState.LOBBY:
            raise GameError(messages.NOT_STARTED)
        return session, await self._state(session)

    async def _newest_game(self, chat_id: int) -> Session:
        """Return the chat's running game, or else the last one it played."""
        session = await self._repository.open_session(chat_id)
        if session is not None and session.state is SessionState.LOBBY:
            raise GameError(messages.NOT_STARTED)
        session = session or await self._repository.latest_game_session(chat_id)
        if session is None:
            raise GameError(messages.NO_GAME_YET)
        return session

    def _require_host(self, session: Session, user_id: int) -> None:
        if session.host_user_id != user_id:
            raise GameError(messages.host_only(session))

    async def _require_free(self, player: Player) -> None:
        """A private message has to map to one game, so a player is in only one."""
        if await self._repository.active_session_for_user(player.user_id) is not None:
            raise GameError(messages.BUSY_ELSEWHERE)

    async def _require_private_chat(self, player: Player) -> None:
        """Secret words and guesses go through the private chat, so it must work."""
        if not await self._notifier.send_private(
            player.user_id, messages.JOINED_PRIVATE
        ):
            raise PrivateChatRequired(messages.private_chat_required(player))


def _attempt_key(state: GameState) -> tuple[str, int, str, int]:
    """Identify the guess attempt in progress, so a late timer can be told apart."""
    return (
        str(state.game_id),
        state.current_round,
        views.current_prompter(state).player_id,
        views.attempt_number(state),
    )
