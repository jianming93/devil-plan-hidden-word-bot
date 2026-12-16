"""The SQLite tables the bot keeps its lobbies and its game log in."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    host_user_id INTEGER NOT NULL,
    game_id TEXT UNIQUE,             -- NULL while in the lobby
    state TEXT NOT NULL CHECK (state IN ('LOBBY', 'PLAYING', 'ENDED')),
    settings_json TEXT NOT NULL,     -- GameSettings.model_dump_json()
    created_at TEXT NOT NULL
);

-- A chat has at most one lobby or running game
CREATE UNIQUE INDEX IF NOT EXISTS sessions_one_open_per_chat
    ON sessions (chat_id) WHERE state != 'ENDED';

CREATE TABLE IF NOT EXISTS session_players (
    session_id INTEGER NOT NULL REFERENCES sessions (id),
    user_id INTEGER NOT NULL,
    display_name TEXT NOT NULL,
    PRIMARY KEY (session_id, user_id)
);

CREATE INDEX IF NOT EXISTS session_players_by_user ON session_players (user_id);

-- Append-only, one row per engine call. Rows are never deleted. A rewind
-- marks the rows it drops from the live game as superseded.
CREATE TABLE IF NOT EXISTS game_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    round_number INTEGER NOT NULL,   -- round the action is in
    round_after INTEGER NOT NULL,    -- state.current_round after it
    action TEXT NOT NULL,            -- an EventAction value
    actor_id TEXT,                   -- NULL when the bot did it
    payload_json TEXT NOT NULL,
    status_after TEXT NOT NULL,      -- a GameStatus value
    state_json TEXT NOT NULL,        -- GameState.model_dump_json()
    superseded INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (game_id, seq)
);

CREATE INDEX IF NOT EXISTS game_events_by_round
    ON game_events (game_id, round_number, seq);
"""
