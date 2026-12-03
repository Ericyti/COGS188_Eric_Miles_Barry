import json
from pathlib import Path

import numpy as np

from SevenWonEnv.envs.mainGameEnv.PlayerClass import DISCARD, WONDER
from wonders.agents.base import Agent
from wonders.features import DEFAULT_WEIGHTS, FEATURE_NAMES, features, weights_vector


def load_weights(path):
    """Read weights saved by scripts/tune_annealing.py (a JSON dict feature -> weight)."""
    with open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("weights", data)


def option_key(option):
    """Options that leave the acting player in the same state share a key.

    Discarding any card gives the same 3 coins, and tucking any card builds the same wonder stage, so those are
    evaluated once (the card given up only matters to the neighbours).
    """
    if option.action in (DISCARD, WONDER):
        return (option.action,)
    return (option.action, option.card.name)


class HeuristicAgent(Agent):
    """One-step look-ahead: pick the option maximising V_w(s') = w . phi(s').

    s' is the state after applying only this player's option (the other players move simultaneously and are
    unknown). With the default hand-set weights this is our greedy benchmark; with weights tuned by simulated
    annealing it is the tuned heuristic agent.
    """

    name = "heuristic"

    def __init__(self, weights=None, seed=None):
        super().__init__(seed)
        if weights is None:
            weights = DEFAULT_WEIGHTS
        elif isinstance(weights, (str, Path)):
            weights = load_weights(weights)
        self.w = weights_vector(weights)

    @property
    def weights(self):
        return dict(zip(FEATURE_NAMES, self.w.tolist()))

    def value(self, env, seat):
        return float(self.w @ features(env, seat))

    def evaluate(self, env, seat, options, kind="turn"):
        """Value of each option (one look-ahead per distinct outcome)."""
        cache = {}
        values = []
        for option in options:
            key = option_key(option)
            if key not in cache:
                cache[key] = self.value(env.preview(seat, option, kind), seat)
            values.append(cache[key])
        return values

    def choose(self, env, seat, options, kind):
        if len(options) == 1:
            return 0
        values = np.array(self.evaluate(env, seat, options, kind))
        best = np.flatnonzero(values >= values.max() - 1e-9)
        return int(self.rng.choice(list(best)))

    def __repr__(self):
        return "HeuristicAgent({})".format(", ".join("{}={:.3g}".format(k, v) for k, v in self.weights.items()))
