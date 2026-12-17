"""Every text the bot sends, so the handlers and the service stay free of wording.

Texts are Telegram HTML. Names and words that players typed are escaped here.
The texts shown in a button's pop-up are plain, because Telegram does not
format those.
"""

from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

from engine.enums import GameStatus
from engine.models import GameState, PlayerRanking

from bot import views
from bot.models import EventAction, GameEvent, Player, Session, SessionState

# The commands shown in Telegram's menu, as (command, description)
GROUP_COMMANDS = [
    ("newgame", "Open a lobby, optionally with a number of rounds"),
    ("join", "Join the lobby"),
    ("leave", "Leave the lobby"),
    ("startgame", "Deal the secret words and start (host)"),
    ("prompt", "Give a prompt word for your secret word"),
    ("status", "Show where the game is"),
    ("scores", "Show the scores"),
    ("history", "Show what happened in a round"),
    ("restoreround", "Rewind to the start of a round (host)"),
    ("cancelgame", "Stop the game or close the lobby (host)"),
    ("help", "How to play"),
]
PRIVATE_COMMANDS = [
    ("start", "Start, or get your pending question again"),
    ("help", "How to play"),
]

GROUP_HELP = (
    "<b>Hidden Word</b>\n"
    "Every round each player hides a secret word. Players then take turns as "
    "the prompter. The prompter gives prompt words until one is close enough "
    "to their secret word, and then everyone else sends me one guess in "
    "private. Each guesser who gets it scores. If nobody does, the prompter "
    "scores and prompts again.\n\n"
    "/newgame [rounds] - open a lobby\n"
    "/join - join the lobby\n"
    "/leave - leave the lobby\n"
    "/startgame - deal the secret words and start (host)\n"
    "/prompt word - give a prompt when it is your turn\n"
    "/status - where the game is\n"
    "/scores - the scores\n"
    "/history [round] - what happened in a round\n"
    "/restoreround n - rewind to the start of round n (host)\n"
    "/cancelgame - stop the game or close the lobby (host)"
)
PRIVATE_HELP = (
    "<b>Hidden Word</b>\n"
    "Games are played in a group chat. Add me to a group and send /newgame "
    "there, or /join a lobby that is open.\n\n"
    "During a game I use this chat for the two things the others must not "
    "see: you pick your secret word here by tapping it, and you send your "
    "guesses here as a plain message."
)

# Replies to commands that cannot be carried out
ANONYMOUS_SENDER = (
    "I can't tell who sent that. Admins have to turn off Remain Anonymous to play."
)
GROUP_ONLY = "That command works in a group chat. Add me to a group and use it there."
NEWGAME_USAGE = "Send /newgame, or /newgame followed by the number of rounds."
PROMPT_USAGE = "Send /prompt followed by one word, such as /prompt river."
RESTORE_USAGE = (
    "Send /restoreround followed by the round number, such as /restoreround 2."
)
HISTORY_USAGE = "Send /history, or /history followed by a round number."
SESSION_ALREADY_OPEN = (
    "This chat already has a lobby or a game. The host can stop it with /cancelgame."
)
NO_SESSION = "There is no game in this chat. Open a lobby with /newgame."
NO_LOBBY = "There is no lobby in this chat. Open one with /newgame."
NO_GAME_YET = "No game has been played in this chat yet. Open a lobby with /newgame."
NOT_STARTED = "The game has not started yet. The host starts it with /startgame."
ALREADY_STARTED = "The game has already started."
JOIN_TOO_LATE = "The game has already started. Join the next one."
ALREADY_JOINED = "You are already in the lobby."
BUSY_ELSEWHERE = (
    "You are already in a lobby or a game in another chat. "
    "You can only play one game at a time."
)
NOT_IN_LOBBY = "You are not in the lobby."
LEAVE_TOO_LATE = (
    "The game has started, so you can't leave. The host can stop it with /cancelgame."
)
HOST_CANNOT_LEAVE = "You are the host. Close the lobby with /cancelgame instead."
SETUP_FAILED = (
    "I could not deal enough secret words for this many players and rounds. "
    "Try again with fewer rounds."
)
NOT_PROMPTING = "Prompts are closed right now. /status shows where the game is."

# Replies in the private chat
JOINED_PRIVATE = (
    "You are in. When the game starts I will send your secret words here, "
    "and this is also where you send your guesses."
)
NOT_IN_GAME = (
    "You are not in a game. Add me to a group and send /newgame there, "
    "or /join a lobby that is open."
)
WAITING_FOR_START = "Your game has not started yet. The host starts it with /startgame."
NOTHING_TO_GUESS = (
    "There is nothing to guess right now. I will message you when there is."
)
PROMPTER_CANNOT_GUESS = (
    "It is your own word being guessed. Give your prompts in the group with /prompt."
)
ALREADY_GUESSED = "You have already sent your guess for this attempt."
GUESS_ONE_WORD = "Send your guess as one word."

# Shown in the pop-up of a secret-word button, so these are plain text
STALE_BUTTON = "This choice is no longer open."
WORD_ALREADY_PICKED = "You have already picked your word for this round."

LOBBY_CLOSED = "The lobby is closed. Open a new one with /newgame."
RESUMED = "I am back after a restart."


def _name(session: Session, player_id: str) -> str:
    return escape(session.name_of(player_id), quote=False)


def _mention(session: Session, player_id: str) -> str:
    """Return the player's name as a link, which notifies them in the group."""
    return f'<a href="tg://user?id={player_id}">{_name(session, player_id)}</a>'


def _word(word: str) -> str:
    return f"<b>{escape(word, quote=False)}</b>"


def _points(count: int) -> str:
    return "1 point" if count == 1 else f"{count} points"


def _names(session: Session, player_ids: Sequence[str]) -> str:
    return ", ".join(_name(session, player_id) for player_id in player_ids)


def _round_title(state: GameState) -> str:
    return f"<b>Round {state.current_round} of {state.total_rounds}</b>"


def _scores(session: Session, state: GameState) -> list[str]:
    """Return one line per player, highest score first."""
    ordered = sorted(
        state.players,
        key=lambda player: (-player.score, session.name_of(player.player_id)),
    )
    return [f"{_name(session, player.player_id)}: {player.score}" for player in ordered]


def _closeness(score: float) -> str:
    """Return a similarity score as a percentage, the way Semantle shows it."""
    return f"{score * 100:.1f}"


def prompt_board(attempts: Sequence[Sequence[tuple[str, float]]]) -> str:
    """Return every prompt shown for the current secret word, with its score.

    Each attempt is its own block, so a later attempt does not hide the
    prompts that came before it. The newest prompt is last.
    """
    if not attempts:
        return "Prompts: none yet"
    lines: list[str] = []
    several = len(attempts) > 1
    for number, prompts in enumerate(attempts, start=1):
        if several:
            lines.append(f"Attempt {number}:")
        lines.extend(f"{_word(word)}  {_closeness(score)}" for word, score in prompts)
    return "\n".join(lines)


# Lobby


def rounds_out_of_range(most: int) -> str:
    return f"The number of rounds has to be from 1 to {most}."


def too_few_players(least: int) -> str:
    return f"A game needs at least {least} players. Others can join with /join."


def host_only(session: Session) -> str:
    return f"Only the host, {_name(session, str(session.host_user_id))}, can do that."


def private_chat_required(player: Player) -> str:
    return (
        f"{escape(player.display_name, quote=False)}, I can't message you yet. "
        "Open a private chat with me, press Start, and then try again here."
    )


def _lobby_players(session: Session) -> str:
    names = ", ".join(
        escape(player.display_name, quote=False) for player in session.players
    )
    return f"Players ({len(session.players)}): {names}"


def lobby_opened(session: Session) -> str:
    rounds = session.settings.total_rounds
    return (
        f"<b>Hidden Word</b>: {_name(session, str(session.host_user_id))} opened "
        f"a lobby for a game of {rounds} {'round' if rounds == 1 else 'rounds'}.\n"
        "Join with /join. The host starts the game with /startgame."
    )


def player_joined(session: Session, player: Player) -> str:
    return (
        f"{escape(player.display_name, quote=False)} joined.\n{_lobby_players(session)}"
    )


def player_left(session: Session, player: Player) -> str:
    return (
        f"{escape(player.display_name, quote=False)} left.\n{_lobby_players(session)}"
    )


def lobby_status(session: Session) -> str:
    rounds = session.settings.total_rounds
    return (
        f"The lobby is open for a game of {rounds} "
        f"{'round' if rounds == 1 else 'rounds'}, hosted by "
        f"{_name(session, str(session.host_user_id))}.\n"
        f"{_lobby_players(session)}\n"
        "Join with /join. The host starts the game with /startgame."
    )


# Secret words


def game_started(session: Session, state: GameState) -> str:
    return (
        f"<b>The game has started</b> with {len(state.players)} players.\n\n"
        f"{round_started(session, state, with_scores=False)}"
    )


def round_started(
    session: Session, state: GameState, *, with_scores: bool = True
) -> str:
    request = (
        "I have sent each of you your secret words in private. "
        "Pick the one to hide this round."
    )
    lines = [_round_title(state), request]
    if with_scores:
        lines.append("Scores: " + ", ".join(_scores(session, state)))
    return "\n".join(lines)


def pick_secret_word(state: GameState) -> str:
    return (
        f"{_round_title(state)}\n"
        "Pick the secret word you want to hide this round. The others will try "
        "to guess it from your prompts."
    )


def word_picked(word: str, round_number: int) -> str:
    return f"Your secret word for round {round_number} is {_word(word)}."


def cannot_message(session: Session, player_ids: Sequence[str]) -> str:
    mentions = ", ".join(_mention(session, player_id) for player_id in player_ids)
    return (
        f"I could not message {mentions}. Open a private chat with me and "
        "press Start, and I will send it again."
    )


# Prompting


def order_drawn(session: Session, order: Sequence[str]) -> str:
    return f"Everyone has picked. Prompting order: {_names(session, order)}."


def prompter_turn(session: Session, state: GameState) -> str:
    settings = state.game_settings
    prompter = _mention(session, views.current_prompter(state).player_id)
    number = views.attempt_number(state)
    if number > 1:
        return (
            f"{prompter} prompts again for the same word "
            f"(attempt {number} of {settings.max_guess_attempts}). "
            "Send /prompt followed by one word."
        )
    return (
        f"{prompter} is the prompter. Send /prompt followed by one word. "
        f"You have up to {settings.max_prompt_count} prompts, and guessing "
        "starts as soon as one is close enough to your secret word."
    )


def not_your_turn(session: Session, prompter_id: str) -> str:
    return f"It is {_name(session, prompter_id)}'s turn to prompt."


def unknown_word(word: str) -> str:
    return f"{_word(word)} is not a word I know. Try another one. It did not count."


def prompt_result(
    session: Session,
    state: GameState,
    word: str,
    auto_hint: str | None,
    attempts: Sequence[Sequence[tuple[str, float]]],
) -> str:
    settings = state.game_settings
    prompter = _name(session, views.current_prompter(state).player_id)
    if auto_hint is not None:
        outcome = (
            f"{prompter} prompts {_word(word)}. That was the last of "
            f"{settings.max_prompt_count} prompts and none was close enough, "
            f"so here is a hint from me: {_word(auto_hint)}."
        )
    elif state.status is GameStatus.GAME_GUESSING:
        outcome = f"{prompter} prompts {_word(word)}. That is close enough."
    else:
        given = len(views.prompts_in_progress(state))
        outcome = (
            f"{prompter} prompts {_word(word)}. Not close enough yet "
            f"({given} of {settings.max_prompt_count} prompts used). Prompt again."
        )
    return f"{outcome}\n{prompt_board(attempts)}"


# Guessing


def guessing_open(
    session: Session,
    state: GameState,
    attempts: Sequence[Sequence[tuple[str, float]]],
) -> str:
    seconds = state.game_settings.duration_for_guessing
    prompter = _name(session, views.current_prompter(state).player_id)
    waiting = views.missing_guesser_ids(state)
    return (
        f"<b>Guessing is open for {seconds} seconds.</b> "
        f"{_names(session, waiting)}: send me your guess for {prompter}'s word "
        "in our private chat.\n"
        f"{prompt_board(attempts)}"
    )


def guess_request(
    session: Session,
    state: GameState,
    attempts: Sequence[Sequence[tuple[str, float]]],
) -> str:
    seconds = state.game_settings.duration_for_guessing
    prompter = _name(session, views.current_prompter(state).player_id)
    return (
        f"Guess {prompter}'s secret word.\n"
        f"{prompt_board(attempts)}\n"
        f"Send me one word here. You have {seconds} seconds."
    )


def guess_received(word: str) -> str:
    return f"Your guess is {_word(word)}. I will show the result in the group."


def time_up(session: Session, player_ids: Sequence[str]) -> str:
    return f"Time is up. No answer from {_names(session, player_ids)}."


def attempt_result(session: Session, score: Mapping[str, Any]) -> str:
    """Describe one scored guess attempt from the payload of its SCORE action."""
    prompter_id = score["prompter_id"]
    points: Mapping[str, int] = score["points"]
    lines = [
        f"<b>Attempt {score['attempt']} on {_name(session, prompter_id)}'s word</b>"
    ]
    anyone_correct = False
    for guess in score["guesses"]:
        guesser = _name(session, guess["player_id"])
        if not guess["word"]:
            lines.append(f"{guesser}: no answer")
        elif guess["player_id"] in points:
            anyone_correct = True
            earned = _points(points[guess["player_id"]])
            lines.append(f"{guesser}: {_word(guess['word'])} - correct, {earned}")
        else:
            lines.append(f"{guesser}: {_word(guess['word'])}")
    if not anyone_correct:
        earned = _points(points.get(prompter_id, 0))
        lines.append(f"Nobody got it, so {_name(session, prompter_id)} earns {earned}.")
    if score["play_finished"]:
        lines.append(f"The word was {_word(score['secret_word'])}.")
    return "\n".join(lines)


# The end of a game


def final_ranking(session: Session, rankings: Sequence[PlayerRanking]) -> str:
    lines = ["<b>The game is over.</b> Final ranking:"]
    lines.extend(
        f"{ranking.rank}. {_name(session, ranking.player_id)}: {_points(ranking.score)}"
        for ranking in rankings
    )
    lines.append("Play again with /newgame.")
    return "\n".join(lines)


def game_cancelled(session: Session, state: GameState) -> str:
    return (
        "The host cancelled the game. Scores when it stopped: "
        + ", ".join(_scores(session, state))
        + ".\nOpen a new lobby with /newgame."
    )


def round_restored(session: Session, state: GameState) -> str:
    return (
        f"The host rewound the game to the start of round {state.current_round}. "
        "What was played after that is kept in the log but no longer counts.\n\n"
        f"{round_started(session, state)}"
    )


def round_out_of_range(current_round: int) -> str:
    if current_round == 1:
        return "The game is in round 1, so that is the only round to choose."
    return f"Choose a round from 1 to {current_round}."


# Status, scores and history


def status(
    session: Session,
    state: GameState,
    attempts: Sequence[Sequence[tuple[str, float]]] = (),
) -> str:
    settings = state.game_settings
    prompter = _name(session, views.current_prompter(state).player_id)
    attempt = f"attempt {views.attempt_number(state)} of {settings.max_guess_attempts}"
    match state.status:
        case GameStatus.GAME_SELECTING_SECRET_WORDS:
            waiting = _names(session, views.unpicked_player_ids(state))
            lines = [
                f"Players are picking their secret words. Still to pick: {waiting}."
            ]
        case GameStatus.GAME_PROMPTING:
            given = len(views.prompts_in_progress(state))
            used = f"{given} of {settings.max_prompt_count} prompts used"
            lines = [
                f"{prompter} is prompting ({attempt}, {used}).",
                prompt_board(attempts),
            ]
        case GameStatus.GAME_GUESSING:
            waiting = _names(session, views.missing_guesser_ids(state))
            lines = [
                f"Guessing {prompter}'s word ({attempt}). Still to guess: {waiting}.",
                prompt_board(attempts),
            ]
        case _:
            lines = ["The game is moving on to its next step."]
    return "\n".join([_round_title(state), *lines])


def scores(session: Session, state: GameState) -> str:
    title = (
        f"Scores in round {state.current_round} of {state.total_rounds}:"
        if session.state is SessionState.PLAYING
        else "Scores of the last game:"
    )
    return "\n".join([f"<b>{title}</b>", *_scores(session, state)])


def round_trace(
    session: Session,
    round_number: int,
    events: Sequence[GameEvent],
    prompt_scores: Mapping[int, tuple[float, float | None]] | None = None,
) -> str:
    """Describe one round action by action, from its rows in the game log.

    Actions that a rewind dropped are counted but not described, because the
    secret words in them can be picked again. A secret word is shown only
    where its play ended.
    """
    live = [event for event in events if not event.superseded]
    lines = [f"<b>Round {round_number}</b>"]
    scores = prompt_scores or {}
    lines.extend(_trace_line(session, event, scores.get(event.seq)) for event in live)
    if len(live) == 0:
        lines.append("Nothing has happened in this round yet.")
    dropped = len(events) - len(live)
    if dropped:
        lines.append(
            f"{dropped} earlier {'action was' if dropped == 1 else 'actions were'} "
            "undone by a rewind and stay in the log."
        )
    return "\n".join(lines)


def _trace_line(
    session: Session,
    event: GameEvent,
    prompt_score: tuple[float, float | None] | None = None,
) -> str:
    actor = _name(session, event.actor_id) if event.actor_id is not None else "The bot"
    payload = event.payload
    match event.action:
        case EventAction.SETUP:
            return (
                f"The secret words were dealt to {_names(session, payload['players'])}."
            )
        case EventAction.SELECT_SECRET_WORD:
            return f"{actor} picked a secret word."
        case EventAction.RANDOMIZE_ORDER:
            return f"Prompting order: {_names(session, payload['order'])}."
        case EventAction.PROMPT:
            line = f"{actor} prompted {_word(payload['word'])}"
            if prompt_score is not None:
                line += f"  {_closeness(prompt_score[0])}"
            line += "."
            if payload.get("auto_hint"):
                line += (
                    f" Out of prompts, so the hint was {_word(payload['auto_hint'])}"
                )
                if prompt_score is not None and prompt_score[1] is not None:
                    line += f"  {_closeness(prompt_score[1])}"
                line += "."
            return line
        case EventAction.GUESS:
            return f"{actor} sent a guess."
        case EventAction.GUESS_TIMEOUT:
            return f"{actor} ran out of time."
        case EventAction.SCORE:
            return attempt_result(session, payload)
        case EventAction.FINALIZE:
            ranking = ", ".join(
                f"{entry['rank']}. {_name(session, entry['player_id'])} ({entry['score']})"
                for entry in payload["rankings"]
            )
            return f"The game ended. Final ranking: {ranking}."
        case EventAction.CANCEL:
            return f"{actor} cancelled the game."
        case EventAction.RESTORE_ROUND:
            return f"{actor} rewound the game to the start of this round."
