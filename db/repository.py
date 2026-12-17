"""Reads and writes the bot's lobbies and its game log.

The game log is append-only. Every engine call adds one row holding the action
and a snapshot of the ``GameState`` after it, so the live game is always the
newest row, a round can be read back action by action, and a game can be
rewound to the start of a round without losing what was played.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import aiosqlite
from bot.models import EventAction, GameEvent, Player, Session, SessionState
from engine.models import GameSettings, GameState

from db.schema import SCHEMA

# Matches when the user in the first parameter is in a lobby or a running game
_USER_IS_BUSY = """
    SELECT 1 FROM session_players
    JOIN sessions ON sessions.id = session_players.session_id
    WHERE session_players.user_id = ? AND sessions.state != 'ENDED'
"""


class Repository:
    """The one place the bot talks to SQLite from."""

    def __init__(self, connection: aiosqlite.Connection) -> None:
        self._db = connection
        # One connection is shared by every chat. The lock keeps one chat's
        # statements out of another chat's transaction.
        self._lock = asyncio.Lock()

    @classmethod
    async def open(cls, path: Path | str) -> "Repository":
        """Open the database at ``path``, creating the file and tables if needed."""
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Autocommit, so the only transactions are the ones started here
        connection = await aiosqlite.connect(path, isolation_level=None)
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA journal_mode = WAL")
        await connection.execute("PRAGMA foreign_keys = ON")
        await connection.executescript(SCHEMA)
        return cls(connection)

    async def close(self) -> None:
        await self._db.close()

    @asynccontextmanager
    async def _transaction(self) -> AsyncGenerator[aiosqlite.Connection]:
        """Run the statements inside as one transaction."""
        async with self._lock:
            await self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                await self._db.execute("ROLLBACK")
                raise
            else:
                await self._db.execute("COMMIT")

    # Sessions

    async def create_session(
        self, chat_id: int, host: Player, settings: GameSettings
    ) -> Session | None:
        """Open a lobby in ``chat_id`` with ``host`` as its first player.

        Returns None, and changes nothing, when the chat already has a lobby
        or a running game, or when the host is in one somewhere else.
        """
        async with self._transaction() as db:
            taken = await db.execute_fetchall(
                "SELECT 1 FROM sessions WHERE chat_id = ? AND state != 'ENDED' "
                f"UNION ALL {_USER_IS_BUSY}",
                (chat_id, host.user_id),
            )
            if list(taken):
                return None
            cursor = await db.execute(
                "INSERT INTO sessions "
                "(chat_id, host_user_id, state, settings_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    chat_id,
                    host.user_id,
                    SessionState.LOBBY.value,
                    settings.model_dump_json(),
                    _now(),
                ),
            )
            session_id = cursor.lastrowid
            await db.execute(
                "INSERT INTO session_players (session_id, user_id, display_name) "
                "VALUES (?, ?, ?)",
                (session_id, host.user_id, host.display_name),
            )
            sessions = await self._sessions("id = ?", (session_id,))
            return sessions[0]

    async def get_session(self, session_id: int) -> Session | None:
        async with self._lock:
            sessions = await self._sessions("id = ?", (session_id,))
        return sessions[0] if sessions else None

    async def open_session(self, chat_id: int) -> Session | None:
        """Return the chat's lobby or running game, if it has one."""
        async with self._lock:
            sessions = await self._sessions(
                "chat_id = ? AND state != 'ENDED'", (chat_id,)
            )
        return sessions[0] if sessions else None

    async def latest_game_session(self, chat_id: int) -> Session | None:
        """Return the chat's newest session that got as far as a dealt game."""
        async with self._lock:
            sessions = await self._sessions(
                "chat_id = ? AND game_id IS NOT NULL ORDER BY id DESC LIMIT 1",
                (chat_id,),
            )
        return sessions[0] if sessions else None

    async def active_session_for_user(self, user_id: int) -> Session | None:
        """Return the lobby or running game the user is in, if any."""
        async with self._lock:
            sessions = await self._sessions(
                "state != 'ENDED' AND id IN "
                "(SELECT session_id FROM session_players WHERE user_id = ?) "
                "ORDER BY id DESC LIMIT 1",
                (user_id,),
            )
        return sessions[0] if sessions else None

    async def playing_sessions(self) -> list[Session]:
        """Return every session with a game in progress."""
        async with self._lock:
            return await self._sessions("state = 'PLAYING' ORDER BY id", ())

    async def add_player(self, session_id: int, player: Player) -> bool:
        """Add ``player`` to a lobby.

        Returns False, and changes nothing, when the session is not a lobby or
        the player is already in a lobby or a running game.
        """
        async with self._lock:
            cursor = await self._db.execute(
                "INSERT INTO session_players (session_id, user_id, display_name) "
                "SELECT ?, ?, ? WHERE EXISTS "
                "(SELECT 1 FROM sessions WHERE id = ? AND state = 'LOBBY') "
                f"AND NOT EXISTS ({_USER_IS_BUSY})",
                (
                    session_id,
                    player.user_id,
                    player.display_name,
                    session_id,
                    player.user_id,
                ),
            )
            return cursor.rowcount == 1

    async def remove_player(self, session_id: int, user_id: int) -> bool:
        """Take a player out of a lobby. Returns whether they were in it."""
        async with self._lock:
            cursor = await self._db.execute(
                "DELETE FROM session_players WHERE session_id = ? AND user_id = ? "
                "AND EXISTS (SELECT 1 FROM sessions WHERE id = ? AND state = 'LOBBY')",
                (session_id, user_id, session_id),
            )
            return cursor.rowcount == 1

    async def end_session(self, session_id: int) -> None:
        async with self._lock:
            await self._db.execute(
                "UPDATE sessions SET state = ? WHERE id = ?",
                (SessionState.ENDED.value, session_id),
            )

    # Game log

    async def start_game(
        self, session_id: int, state: GameState, payload: Mapping[str, Any]
    ) -> None:
        """Log the deal as the game's first action and move the lobby to playing."""
        async with self._transaction() as db:
            cursor = await db.execute(
                "UPDATE sessions SET state = ?, game_id = ? "
                "WHERE id = ? AND state = 'LOBBY'",
                (SessionState.PLAYING.value, str(state.game_id), session_id),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"Session {session_id} is not a lobby")
            await self._insert_event(
                state,
                action=EventAction.SETUP,
                round_number=state.current_round,
                actor_id=None,
                payload=payload,
            )

    async def append_event(
        self,
        state: GameState,
        *,
        action: EventAction,
        round_number: int,
        actor_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
        ends_session: bool = False,
    ) -> int:
        """Log one action with ``state``, the game as it is after the action.

        ``round_number`` is the round the action was taken in, which is one
        less than ``state.current_round`` when the action moved the game into
        the next round. ``ends_session`` also closes the game's session, in
        the same transaction. Returns the action's place in the game.
        """
        async with self._transaction() as db:
            seq = await self._insert_event(
                state,
                action=action,
                round_number=round_number,
                actor_id=actor_id,
                payload=payload or {},
            )
            if ends_session:
                await db.execute(
                    "UPDATE sessions SET state = ? WHERE game_id = ?",
                    (SessionState.ENDED.value, str(state.game_id)),
                )
            return seq

    async def latest_state(self, game_id: UUID) -> GameState | None:
        """Return the live game, which is the snapshot on the newest row."""
        async with self._lock:
            rows = await self._db.execute_fetchall(
                "SELECT state_json FROM game_events WHERE game_id = ? "
                "ORDER BY seq DESC LIMIT 1",
                (str(game_id),),
            )
        for row in rows:
            return GameState.model_validate_json(row["state_json"])
        return None

    async def round_events(self, game_id: UUID, round_number: int) -> list[GameEvent]:
        """Return every action logged in one round, oldest first.

        Actions a rewind dropped are included and marked as superseded.
        """
        async with self._lock:
            rows = await self._db.execute_fetchall(
                "SELECT seq, round_number, round_after, action, actor_id, "
                "payload_json, status_after, superseded, created_at "
                "FROM game_events WHERE game_id = ? AND round_number = ? ORDER BY seq",
                (str(game_id), round_number),
            )
        return [
            GameEvent(
                seq=row["seq"],
                round_number=row["round_number"],
                round_after=row["round_after"],
                action=row["action"],
                actor_id=row["actor_id"],
                payload=json.loads(row["payload_json"]),
                status_after=row["status_after"],
                superseded=bool(row["superseded"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def restore_round(
        self, game_id: UUID, round_number: int, *, actor_id: str | None = None
    ) -> GameState:
        """Rewind the game to the start of ``round_number`` and return that state.

        The start of a round is the oldest live row that left the game in that
        round: the deal for round 1, and otherwise the scoring that ended the
        round before. Every row after it is marked as superseded, and a new
        row holding a copy of its snapshot becomes the live game. Raises
        ``LookupError`` when the game never reached that round.
        """
        async with self._transaction() as db:
            rows = await db.execute_fetchall(
                "SELECT seq, state_json FROM game_events "
                "WHERE game_id = ? AND round_after = ? AND superseded = 0 "
                "ORDER BY seq LIMIT 1",
                (str(game_id), round_number),
            )
            start = next(iter(rows), None)
            if start is None:
                raise LookupError(f"Game {game_id} has no round {round_number}")
            newest = await db.execute_fetchall(
                "SELECT round_after FROM game_events WHERE game_id = ? "
                "ORDER BY seq DESC LIMIT 1",
                (str(game_id),),
            )
            from_round = next(iter(newest))["round_after"]
            cursor = await db.execute(
                "UPDATE game_events SET superseded = 1 "
                "WHERE game_id = ? AND seq > ? AND superseded = 0",
                (str(game_id), start["seq"]),
            )
            state = GameState.model_validate_json(start["state_json"])
            await self._insert_event(
                state,
                action=EventAction.RESTORE_ROUND,
                round_number=round_number,
                actor_id=actor_id,
                payload={
                    "round": round_number,
                    "from_round": from_round,
                    "restored_seq": start["seq"],
                    "superseded_count": cursor.rowcount,
                },
            )
            return state

    # Helpers. These do not take the lock, so the caller must hold it.

    async def _sessions(self, where: str, parameters: Sequence[Any]) -> list[Session]:
        rows = await self._db.execute_fetchall(
            f"SELECT * FROM sessions WHERE {where}", parameters
        )
        sessions: list[Session] = []
        for row in rows:
            players = await self._db.execute_fetchall(
                "SELECT user_id, display_name FROM session_players "
                "WHERE session_id = ? ORDER BY rowid",
                (row["id"],),
            )
            sessions.append(
                Session(
                    id=row["id"],
                    chat_id=row["chat_id"],
                    host_user_id=row["host_user_id"],
                    game_id=row["game_id"],
                    state=row["state"],
                    settings=GameSettings.model_validate_json(row["settings_json"]),
                    players=[
                        Player(
                            user_id=player["user_id"],
                            display_name=player["display_name"],
                        )
                        for player in players
                    ],
                    created_at=row["created_at"],
                )
            )
        return sessions

    async def _insert_event(
        self,
        state: GameState,
        *,
        action: EventAction,
        round_number: int,
        actor_id: str | None,
        payload: Mapping[str, Any],
    ) -> int:
        game_id = str(state.game_id)
        rows = await self._db.execute_fetchall(
            "INSERT INTO game_events (game_id, seq, round_number, round_after, "
            "action, actor_id, payload_json, status_after, state_json, created_at) "
            "SELECT ?, COALESCE(MAX(seq), 0) + 1, ?, ?, ?, ?, ?, ?, ?, ? "
            "FROM game_events WHERE game_id = ? RETURNING seq",
            (
                game_id,
                round_number,
                state.current_round,
                action.value,
                actor_id,
                json.dumps(payload),
                state.status.value,
                state.model_dump_json(),
                _now(),
                game_id,
            ),
        )
        return next(iter(rows))["seq"]


def _now() -> str:
    return datetime.now(UTC).isoformat()
