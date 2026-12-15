"""The core engine for the game.

This module contains the core logic and lifecycle for the game.
However, it does not contain loading of the states in here.
"""

import random

from inference.factory import get_similarity_model

from engine.enums import GameStatus
from engine.models import (
    GameSettings,
    GameState,
    GuessAttempt,
    PlayerGuess,
    PlayerRanking,
    PlayerState,
    RoundRecord,
    SecretWordPlay,
)
from engine.word_generator import generate_word_pool, sample_words


def setup_game(game_settings: GameSettings, player_ids: list[str]) -> GameState:
    """Create a game and deal each player a private set of secret words.

    The shared pool is built from ``game_settings`` and is not saved with the
    game. Words the similarity model does not know are left out, because their
    prompts could not be scored. ``game_settings.seed`` makes the pool sample
    and the deal repeatable. The game starts in secret-word selection.
    """
    model = get_similarity_model(game_settings.similarity_mode)
    word_pool = [
        word for word in generate_word_pool(game_settings) if model.contains(word)
    ]
    rounds = game_settings.total_rounds
    drawn = sample_words(
        word_pool,
        rounds * len(player_ids),
        rng=random.Random(game_settings.seed),
    )
    players = [
        PlayerState(
            player_id=player_id,
            secret_words=drawn[index * rounds : (index + 1) * rounds],
            used_secret_words=set(),
            current_secret_word="",
            score=0,
        )
        for index, player_id in enumerate(player_ids)
    ]
    return GameState(
        game_settings=game_settings,
        players=players,
        status=GameStatus.GAME_SELECTING_SECRET_WORDS,
        current_round=1,
        total_rounds=rounds,
        current_prompter_index=0,
    )


def select_secret_words(
    game_state: GameState, player_id: str, secret_word: str
) -> GameState:
    """Set one player's current secret word from that player's own list.

    The word must still be in the player's list and must not have been used.
    The list itself stays in place. After every player has chosen, the game
    moves on to randomizing the player order.
    """
    if game_state.status is not GameStatus.GAME_SELECTING_SECRET_WORDS:
        raise ValueError(
            "Secret words can only be selected during "
            f"{GameStatus.GAME_SELECTING_SECRET_WORDS.value}"
        )

    found = False
    for player in game_state.players:
        # if not matched, continue looping
        if player.player_id != player_id:
            continue
        # must have matched if the above conditional is not met
        found = True
        if player.current_secret_word:
            raise ValueError(f"{player_id} has already selected a secret word")
        if secret_word in player.used_secret_words:
            raise ValueError(f"{player_id} has already used {secret_word}")
        if secret_word not in player.secret_words:
            raise ValueError(f"{secret_word} is not one of {player_id}'s secret words")
        player.current_secret_word = secret_word
        break

    # if player_id is not found, raise an error
    if not found:
        raise ValueError(f"Unknown player {player_id}")

    # keep the choice in this round's record so it survives later rounds,
    # starting the record if this is the first action of the round
    rounds = game_state.rounds
    if not rounds or rounds[-1].round_number != game_state.current_round:
        rounds.append(RoundRecord(round_number=game_state.current_round))
    rounds[-1].secret_words[player_id] = secret_word

    # check through if all players have selected a secret word
    # if have, game can move on to randomizing the player order
    if all(player.current_secret_word for player in game_state.players):
        game_state.status = GameStatus.GAME_RANDOMIZING_PLAYER_ORDER
    return game_state


def randomizing_player_order(game_state: GameState) -> GameState:
    """Randomize the order of the players.

    The players are randomized using the Fisher-Yates shuffle algorithm.
    """
    if game_state.status is not GameStatus.GAME_RANDOMIZING_PLAYER_ORDER:
        raise ValueError(
            "Player order can only be randomized during "
            f"{GameStatus.GAME_RANDOMIZING_PLAYER_ORDER.value}"
        )
    # Shuffle the players in place
    random.shuffle(game_state.players)
    # Keep this round's order, because the next round shuffles again
    rounds = game_state.rounds
    if not rounds or rounds[-1].round_number != game_state.current_round:
        rounds.append(RoundRecord(round_number=game_state.current_round))
    rounds[-1].player_order = [player.player_id for player in game_state.players]
    # Reset the prompter index to 0
    game_state.current_prompter_index = 0
    # Move to the next status
    game_state.status = GameStatus.GAME_PROMPTING
    return game_state


def prompting_words(game_state: GameState, player_id: str, prompt: str) -> GameState:
    """Record one prompt word from the current prompter.

    The prompting ends, and the game moves on to guessing, once a prompt's
    similarity to the secret word passes the threshold. If the prompter runs
    out of prompts first, a hint is picked for them. A prompt the similarity
    model does not know raises ``UnknownWordError`` and changes nothing.
    """
    if game_state.status is not GameStatus.GAME_PROMPTING:
        raise ValueError(
            f"Words can only be prompted during {GameStatus.GAME_PROMPTING.value}"
        )
    # Check if the player is the current prompter
    prompter = game_state.players[game_state.current_prompter_index]
    if prompter.player_id != player_id:
        raise ValueError(f"Player {player_id} is not the current prompter")

    # Compute the similarity score of the prompt word. This comes before
    # anything is recorded, so a word the model does not know changes nothing.
    settings = game_state.game_settings
    model = get_similarity_model(settings.similarity_mode)
    similarity_score = model.compute_similarity_score(
        prompt, prompter.current_secret_word, settings.similarity_metric
    )
    # If the similarity score of the prompt word is greater than the setting threshold,
    # the game moves on to guessing. Otherwise, if prompter has already prompt up
    # to number of times allowed per prompt, the game will auto select a word hint that
    # is most similar to the secret word.

    # Find this round's record, starting it if this is the round's first action
    rounds = game_state.rounds
    if not rounds or rounds[-1].round_number != game_state.current_round:
        rounds.append(RoundRecord(round_number=game_state.current_round))
    # Find the prompter's play in this round, starting it on their first prompt
    play = next(
        (play for play in rounds[-1].plays if play.prompter_id == player_id), None
    )
    if play is None:
        play = SecretWordPlay(
            prompter_id=player_id,
            secret_word=prompter.current_secret_word,
        )
        rounds[-1].plays.append(play)
    # Once an attempt has guesses, further prompts belong to a new attempt
    if not play.attempts or play.attempts[-1].guesses:
        play.attempts.append(GuessAttempt())
    attempt = play.attempts[-1]
    attempt.prompts.append(prompt)

    # Similarity score surpasses threshold, move on to guessing
    if similarity_score > settings.similarity_threshold:
        game_state.status = GameStatus.GAME_GUESSING
    # Auto select a word hint that is most similar to the secret word
    elif len(attempt.prompts) >= settings.max_prompt_count:
        # Skip every word already shown for this secret word, so a later
        # attempt does not reveal the same hint again
        shown = [word for past in play.attempts for word in past.prompts]
        attempt.prompts.append(
            model.auto_select_word_hint(prompter.current_secret_word, exclude=shown)
        )
        game_state.status = GameStatus.GAME_GUESSING
    # Prompter has not yet reached the maximum number of prompts and similarity score does not surpass threshold, prompt again
    else:
        game_state.status = GameStatus.GAME_PROMPTING
    return game_state


def guessing_words(
    game_state: GameState, player_id: str, guessed_word: str
) -> GameState:
    if game_state.status is not GameStatus.GAME_GUESSING:
        raise ValueError(
            f"Words can only be guessed during {GameStatus.GAME_GUESSING.value}"
        )

    prompter = game_state.players[game_state.current_prompter_index]
    guesser = next(
        (player for player in game_state.players if player.player_id == player_id),
        None,
    )
    if guesser is None:
        raise ValueError(f"Unknown player {player_id}")
    if guesser.player_id == prompter.player_id:
        raise ValueError(f"Player {player_id} is the prompter")

    # Find this round's record, starting it if this is the round's first action
    rounds = game_state.rounds
    if not rounds or rounds[-1].round_number != game_state.current_round:
        rounds.append(RoundRecord(round_number=game_state.current_round))
    # Find the prompter's play in this round, starting it if there is none yet
    play = next(
        (play for play in rounds[-1].plays if play.prompter_id == prompter.player_id),
        None,
    )
    if play is None:
        play = SecretWordPlay(
            prompter_id=prompter.player_id,
            secret_word=prompter.current_secret_word,
        )
        rounds[-1].plays.append(play)
    # Guesses go on the attempt in progress
    if not play.attempts:
        play.attempts.append(GuessAttempt())
    attempt = play.attempts[-1]
    if any(guess.player_id == player_id for guess in attempt.guesses):
        raise ValueError(f"{player_id} has already guessed in this attempt")
    attempt.guesses.append(PlayerGuess(player_id=player_id, word=guessed_word))

    guessed_ids = {guess.player_id for guess in attempt.guesses}
    every_guesser_has_answered = all(
        player.player_id in guessed_ids
        for player in game_state.players
        if player.player_id != prompter.player_id
    )
    if every_guesser_has_answered:
        game_state.status = GameStatus.GAME_SCORING
    return game_state


def scoring_players(game_state: GameState) -> GameState:
    """Score the guess attempt that just finished, then move the game on.

    Every guesser who got the secret word earns the round's guesser points. If
    no guesser got it, the prompter earns that attempt's points times the
    round's multiplier. The prompter then prompts again if attempts remain.
    Otherwise the turn passes to the next prompter, the next round, or
    finalizing.
    """
    if game_state.status is not GameStatus.GAME_SCORING:
        raise ValueError(
            f"Players can only be scored during {GameStatus.GAME_SCORING.value}"
        )

    settings = game_state.game_settings
    prompter = game_state.players[game_state.current_prompter_index]
    # The attempt to score is the last one on the prompter's play this round
    rounds = game_state.rounds
    play = None
    if rounds and rounds[-1].round_number == game_state.current_round:
        play = next(
            (
                play
                for play in rounds[-1].plays
                if play.prompter_id == prompter.player_id
            ),
            None,
        )
    if play is None or not play.attempts:
        raise ValueError("There is no guess attempt to score")
    attempt = play.attempts[-1]

    # A guess is correct when it matches the secret word, ignoring case and
    # surrounding spaces
    secret_word = play.secret_word.strip().casefold()
    correct_guesser_ids = [
        guess.player_id
        for guess in attempt.guesses
        if guess.word.strip().casefold() == secret_word
    ]
    round_index = game_state.current_round - 1
    if correct_guesser_ids:
        # Each correct guesser gets the points for this round
        guesser_points = settings.guesser_points_per_round[round_index]
        attempt.points = dict.fromkeys(correct_guesser_ids, guesser_points)
    else:
        # Everyone missed, so the prompter gets this attempt's points for this round
        attempt.points = {
            prompter.player_id: settings.prompter_points_per_attempt[
                len(play.attempts) - 1
            ]
            * settings.prompter_round_multipliers[round_index]
        }
    for player in game_state.players:
        player.score += attempt.points.get(player.player_id, 0)

    if not correct_guesser_ids and len(play.attempts) < settings.max_guess_attempts:
        # Everyone missed and attempts remain, so the same prompter prompts again
        game_state.status = GameStatus.GAME_PROMPTING
    elif game_state.current_prompter_index + 1 < len(game_state.players):
        # This secret word is done, so the next player becomes the prompter
        game_state.current_prompter_index += 1
        game_state.status = GameStatus.GAME_PROMPTING
    elif game_state.current_round < settings.total_rounds:
        # Every player has prompted, so the next round starts with new secret words
        for player in game_state.players:
            player.used_secret_words.add(player.current_secret_word)
            player.current_secret_word = ""
        game_state.current_round += 1
        game_state.current_prompter_index = 0
        game_state.status = GameStatus.GAME_SELECTING_SECRET_WORDS
    else:
        # The last round is over
        game_state.status = GameStatus.GAME_FINALIZING
    return game_state


def finalizing_game(game_state: GameState) -> GameState:
    """Rank the players by their final score and end the game.

    The rankings are stored best first. Players with the same score share a
    rank and the next rank is skipped, so scores 10, 10, 5 rank 1, 1, 3.
    """
    if game_state.status is not GameStatus.GAME_FINALIZING:
        raise ValueError(
            f"Game can only be finalized during {GameStatus.GAME_FINALIZING.value}"
        )

    # Highest score first. Tied players are listed by player ID, so the result
    # does not depend on the last round's shuffle
    ordered = sorted(
        game_state.players, key=lambda player: (-player.score, player.player_id)
    )
    rankings: list[PlayerRanking] = []
    for position, player in enumerate(ordered, start=1):
        # Players with the same score share the rank of the first of them
        rank = (
            rankings[-1].rank
            if rankings and rankings[-1].score == player.score
            else position
        )
        rankings.append(
            PlayerRanking(rank=rank, player_id=player.player_id, score=player.score)
        )
    game_state.rankings = rankings
    game_state.status = GameStatus.GAME_COMPLETED
    return game_state


def cancel_game(game_state: GameState) -> GameState:
    """Stop a game that is still in progress.

    The rounds and scores played so far are kept, so the game can still be
    replayed up to this point. No rankings are made, because a cancelled game
    has no result.
    """
    if game_state.status in (GameStatus.GAME_COMPLETED, GameStatus.GAME_CANCELLED):
        raise ValueError(
            f"Game has already ended with status {game_state.status.value}"
        )
    game_state.status = GameStatus.GAME_CANCELLED
    return game_state
