"""Play one seeded game and turn it into data rows.

Two tables come out of a game (see the Data section of the proposal):
  * player rows: one per player per game, with final score, score breakdown, win and margin (used for metrics);
  * decision rows (optional): one per decision with what the deciding player could observe, the action taken and,
    once the game ends, that player's outcome. Card sets are stored as space-separated card codes
    (see SevenWonEnv.envs.SevenWonderEnv.CARD_NAMES); ``multi_hot`` turns them into 75-wide 0/1 vectors.
"""
import numpy as np

from SevenWonEnv.envs.SevenWonderEnv import CARD_CODES, N_CARDS, SevenWonderEnv
from wonders.agents import make_agent

RESOURCE_KEYS = ("wood", "clay", "ore", "stone", "papyrus", "glass", "loom", "compass", "wheel", "tablet", "shield")
COLOR_KEYS = ("brown", "grey", "blue", "yellow", "red", "green", "purple")


def _codes(cards):
    return " ".join(str(CARD_CODES[card.name]) for card in cards)


def multi_hot(code_strings):
    """Iterable of space-separated card-code strings -> (n, 75) array of 0/1."""
    code_strings = list(code_strings)
    out = np.zeros((len(code_strings), N_CARDS), dtype=np.int8)
    for row, codes in enumerate(code_strings):
        if isinstance(codes, str) and codes:
            out[row, [int(c) for c in codes.split()]] = 1
    return out


def decision_record(env, seat, options, index, kind, seconds):
    p = env.playerList[seat]
    chosen = options[index]
    record = {
        "age": env.age,
        "turn": env.turn + 1,
        "kind": kind,
        "seat": seat,
        "wonder": p.wonders.name,
        "side": p.wonders.side,
        "stage": p.wonders.stage,
        "coins": p.coin,
        "military": p.warVP - p.warLoseVP,
        **{"res_" + k: p.resource[k] for k in RESOURCE_KEYS},
        **{"color_" + k: p.color[k] for k in COLOR_KEYS},
        "hand": _codes(p.hand),
        "built": _codes(p.card),
    }
    for side, neighbour in (("left", p.left), ("right", p.right)):
        record[side + "_coins"] = neighbour.coin
        record[side + "_shields"] = neighbour.resource["shield"]
        record[side + "_stage"] = neighbour.wonders.stage
        record[side + "_built"] = _codes(neighbour.card)
    record.update(
        {
            "n_options": len(options),
            "action_card": CARD_CODES[chosen.card.name],
            "action_card_name": chosen.card.name,
            "action_type": chosen.action_name,
            "cost_left": chosen.left,
            "cost_right": chosen.right,
            "decision_seconds": seconds,
        }
    )
    return record


def play_game(agents, seed, game_id=None, sides="random", log_decisions=False, extra=None):
    """Play one game.

    Args:
        agents: list of agent spec strings, one per seat (seat 1 first); its length is the player count.
        seed: game seed (deal, boards and every agent's randomness).
        game_id: identifier stored on every row (defaults to the seed).
        log_decisions: also return one row per decision.
        extra: dict of columns added to every row (e.g. matchup name).

    Returns:
        (player_rows, decision_rows) as lists of dicts.
    """
    game_id = seed if game_id is None else game_id
    extra = dict(extra or {})
    env = SevenWonderEnv(player=len(agents), seed=seed, sides=sides)
    env.setPersonality([make_agent(spec) for spec in agents])
    seconds = {seat: 0.0 for seat in env.seats()}
    moves = {seat: 0 for seat in env.seats()}
    decisions = []

    def hook(game, seat, options, index, kind, elapsed):
        seconds[seat] += elapsed
        moves[seat] += 1
        if log_decisions:
            decisions.append(decision_record(game, seat, options, index, kind, elapsed))

    env.decision_hook = hook
    results = env.play_game()

    base = {"game_id": game_id, "seed": seed, "n_players": len(agents), **extra}
    players = []
    for seat in env.seats():
        players.append(
            {
                **base,
                "seat": seat,
                "agent": agents[seat - 1],
                **results[seat],
                "decisions": moves[seat],
                "seconds_per_move": seconds[seat] / max(moves[seat], 1),
            }
        )
    for record in decisions:
        outcome = results[record["seat"]]
        record.update(base)
        record["agent"] = agents[record["seat"] - 1]
        record["final_score"] = outcome["score"]
        record["won"] = outcome["won"]
        record["margin"] = outcome["margin"]
    return players, decisions
