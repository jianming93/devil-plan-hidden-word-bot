"""Questions the bot asks of a ``GameState`` without changing it."""

from engine.enums import GameStatus
from engine.models import GameState, PlayerState, SecretWordPlay


def current_prompter(state: GameState) -> PlayerState:
    return state.players[state.current_prompter_index]


def current_play(state: GameState) -> SecretWordPlay | None:
    """Return the current prompter's play this round, if they have prompted."""
    if not state.rounds or state.rounds[-1].round_number != state.current_round:
        return None
    prompter_id = current_prompter(state).player_id
    return next(
        (play for play in state.rounds[-1].plays if play.prompter_id == prompter_id),
        None,
    )


def attempt_number(state: GameState) -> int:
    """Return which guess attempt on the current secret word is in progress, from 1.

    While prompting, an attempt that already has guesses has been scored, so
    the next prompt starts a new one.
    """
    play = current_play(state)
    if play is None or not play.attempts:
        return 1
    scored = state.status is GameStatus.GAME_PROMPTING and play.attempts[-1].guesses
    return len(play.attempts) + (1 if scored else 0)


def prompts_in_progress(state: GameState) -> list[str]:
    """Return the prompts given so far in the attempt that is in progress."""
    play = current_play(state)
    if play is None or len(play.attempts) < attempt_number(state):
        return []
    return list(play.attempts[-1].prompts)


def prompts_by_attempt(state: GameState) -> list[list[str]]:
    """Return every prompt shown for the current secret word, one list per attempt."""
    play = current_play(state)
    if play is None:
        return []
    return [list(attempt.prompts) for attempt in play.attempts if attempt.prompts]


def guesser_ids(state: GameState) -> list[str]:
    """Return everyone but the current prompter, in player order."""
    prompter_id = current_prompter(state).player_id
    return [
        player.player_id for player in state.players if player.player_id != prompter_id
    ]


def missing_guesser_ids(state: GameState) -> list[str]:
    """Return the guessers who have not answered the attempt in progress."""
    play = current_play(state)
    guessed = (
        {guess.player_id for guess in play.attempts[-1].guesses}
        if play is not None and play.attempts
        else set()
    )
    return [player_id for player_id in guesser_ids(state) if player_id not in guessed]


def unpicked_player_ids(state: GameState) -> list[str]:
    """Return the players who have not chosen this round's secret word."""
    return [
        player.player_id for player in state.players if not player.current_secret_word
    ]


def unused_word_indexes(player: PlayerState) -> list[int]:
    """Return where the words the player can still pick sit in their dealt words."""
    return [
        index
        for index, word in enumerate(player.secret_words)
        if word not in player.used_secret_words
    ]
