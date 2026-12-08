"""Play one seeded game and turn it into data rows.

Two tables come out of a game (see the Data section of the proposal):
  * player rows: one per player per game, with final score, score breakdown, win and margin (used for metrics);
  * decision rows (optional): one per decision with everything the deciding player has observed (see
    ``decision_record``), every legal option, the action taken and, once the game ends, that player's outcome.
    Card sets are stored as space-separated card codes (see SevenWonEnv.envs.SevenWonderEnv.CARD_NAMES);
    ``multi_hot`` turns them into 75-wide 0/1 vectors.
"""
import numpy as np

from SevenWonEnv.envs.SevenWonderEnv import ACTION_NAMES, CARD_CODES, N_CARDS, SevenWonderEnv
from SevenWonEnv.envs.mainGameEnv.PlayerClass import BUILD, BUILD_FREE
from wonders.agents import make_agent

MAX_OPPONENTS = 6
PHASES = {"turn": "turn", "seventh_card": "end_of_age", "discard_build": "end_of_turn"}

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


def _board(env, seat):
    p = env.playerList[seat]
    return {
        "seat": seat,
        "wonder": p.wonders.name,
        "side": p.wonders.side,
        "stage": p.wonders.stage,
        "coins": p.coin,
        "shields": p.resource["shield"],
        "military": p.warVP - p.warLoseVP,
        "built": _codes(p.card),
    }


def observed_history(env, seat):
    """What `seat` has seen so far, as strings (the information its determinization uses).

    seen_hands: "age.move=codes;..." every hand it held (move 7 = the last card of an Age);
    moves_seen: "age.move.seat=action:code;..." every move, code -1 when the card was hidden from `seat`;
    looks: "age.turn.seat=code;..." Halicarnassus' builds from the discard pile (-1: nothing buildable);
    pile_seen: "age.turn=codes;..." the discard piles `seat` looked through as Halicarnassus.
    """
    hands, moves, looks, piles = [], [], [], []
    for age in sorted(env.history):
        rec = env.history[age]
        for i, step in enumerate(rec["turns"] + ([rec["end"]] if rec["end"] is not None else [])):
            tag = "{}.{}".format(age, i + 1)
            hands.append("{}={}".format(tag, _codes(step["hands"][seat])))
            for s in sorted(step["events"]):
                action, card = step["events"][s]
                code = CARD_CODES[card.name] if s == seat or action in (BUILD, BUILD_FREE) else -1
                moves.append("{}.{}={}:{}".format(tag, s, ACTION_NAMES[action], code))
    for entry in env.discardBuilds:
        code = CARD_CODES[entry["card"].name] if entry["card"] is not None else -1
        looks.append("{}.{}.{}={}".format(entry["age"], entry["turn"], entry["seat"], code))
        if entry["seat"] == seat:
            piles.append("{}.{}={}".format(entry["age"], entry["turn"], " ".join(str(CARD_CODES[n]) for n in entry["pile"])))
    return {"seen_hands": ";".join(hands), "moves_seen": ";".join(moves), "looks": ";".join(looks),
            "pile_seen": ";".join(piles)}


def decision_record(env, seat, options, index, kind, seconds):
    """One decision: the decider's city, every opponent's public city (opp1 = left neighbour, then further left,
    so opp{N-1} = right neighbour; empty beyond N-1), what it has observed this game, every legal option
    ("code:left:right", code = card code * 4 + action code) and the option taken.

    turn is the turn the decision belongs to: a normal move (phase "turn"), Halicarnassus building from the
    discard pile at the end of that turn (phase "end_of_turn"), or Babylon's last card after turn 6
    (phase "end_of_age").
    """
    p = env.playerList[seat]
    chosen = options[index]
    record = {
        "age": env.age,
        "turn": env.turn + 1 if kind == "turn" else env.turn,
        "phase": PHASES[kind],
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
    for k in range(1, MAX_OPPONENTS + 1):
        board = _board(env, (seat - 1 - k) % env.player + 1) if k < env.player else {}
        for key in ("seat", "wonder", "side", "stage", "coins", "shields", "military", "built"):
            record["opp{}_{}".format(k, key)] = board.get(key)
    record["n_discarded"] = len(env.discarded)
    record["pile_now"] = _codes(env.discarded) if kind == "discard_build" else ""  # Halicarnassus looks through it
    record.update(observed_history(env, seat))
    record.update(
        {
            "n_options": len(options),
            "options": " ".join("{}:{}:{}".format(o.code, o.left, o.right) for o in options),
            "option_index": index,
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
    problems = env.check()
    if problems:
        raise RuntimeError("game {} broke the rules: {}".format(game_id, "; ".join(problems[:5])))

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
