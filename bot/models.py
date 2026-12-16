"""Data models for what the bot keeps around a game.

The engine's ``GameState`` knows nothing about Telegram. These models hold the
rest: which chat a game belongs to, who joined it, and the log of every action.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from engine.enums import GameStatus
from engine.models import GameSettings
from pydantic import BaseModel, Field


class SessionState(StrEnum):
    # Players are joining and the game has not been dealt yet
    LOBBY = "LOBBY"
    PLAYING = "PLAYING"
    # Completed, cancelled, or a lobby that was closed
    ENDED = "ENDED"


class EventAction(StrEnum):
    SETUP = "SETUP"
    SELECT_SECRET_WORD = "SELECT_SECRET_WORD"
    RANDOMIZE_ORDER = "RANDOMIZE_ORDER"
    PROMPT = "PROMPT"
    GUESS = "GUESS"
    # A guesser sent nothing before the timer ran out
    GUESS_TIMEOUT = "GUESS_TIMEOUT"
    SCORE = "SCORE"
    FINALIZE = "FINALIZE"
    CANCEL = "CANCEL"
    RESTORE_ROUND = "RESTORE_ROUND"


class Player(BaseModel):
    user_id: int = Field(..., description="The player's Telegram user ID.")
    display_name: str = Field(
        ..., description="The player's Telegram name when they joined."
    )

    @property
    def player_id(self) -> str:
        """The ID the engine knows this player by."""
        return str(self.user_id)


class Session(BaseModel):
    id: int = Field(..., description="The session ID.")
    chat_id: int = Field(..., description="The group chat the game is played in.")
    host_user_id: int = Field(..., description="The player who opened the lobby.")
    game_id: UUID | None = Field(
        default=None, description="The engine's game ID. None while in the lobby."
    )
    state: SessionState = Field(..., description="Where the session is in its life.")
    settings: GameSettings = Field(
        ..., description="The settings the game is dealt with."
    )
    players: list[Player] = Field(
        default_factory=list, description="The players, in the order they joined."
    )
    created_at: datetime = Field(..., description="When the lobby was opened.")

    def player(self, user_id: int) -> Player | None:
        return next(
            (player for player in self.players if player.user_id == user_id), None
        )

    def name_of(self, player_id: str) -> str:
        """Return the display name for one of the engine's player IDs."""
        return next(
            (
                player.display_name
                for player in self.players
                if player.player_id == player_id
            ),
            player_id,
        )


class GameEvent(BaseModel):
    """One row of the action log. The state snapshot is not loaded with it."""

    seq: int = Field(..., ge=1, description="The action's place in the game, from 1.")
    round_number: int = Field(..., ge=1, description="The round the action is in.")
    round_after: int = Field(
        ..., ge=1, description="The game's current round after the action."
    )
    action: EventAction = Field(..., description="What was done.")
    actor_id: str | None = Field(
        default=None, description="The player who did it. None when the bot did."
    )
    payload: dict[str, Any] = Field(
        default_factory=dict, description="The details of the action."
    )
    status_after: GameStatus = Field(
        ..., description="The game's status after the action."
    )
    superseded: bool = Field(
        default=False,
        description="Whether a later rewind dropped this action from the live game.",
    )
    created_at: datetime = Field(..., description="When the action was logged.")


class WordButton(BaseModel):
    """One secret word a player can pick by tapping it in their private chat."""

    label: str = Field(..., description="The word shown on the button.")
    session_id: int = Field(..., description="The session the choice is for.")
    round_number: int = Field(..., ge=1, description="The round the choice is for.")
    index: int = Field(
        ..., ge=0, description="The word's place in the player's dealt words."
    )
