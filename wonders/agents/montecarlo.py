import numpy as np

from SevenWonEnv.envs.hiddenInfo import InconsistentWorld
from wonders.agents.base import Agent
from wonders.agents.heuristic import HeuristicAgent


def random_rollout(rng):
    """Rollout policy: every player picks a uniformly random legal option."""

    def policy(env, seat, options, kind):
        return rng.randrange(len(options))

    return policy


ROLLOUT_POLICIES = {"random": random_rollout}


class MonteCarloAgent(Agent):
    """Flat Monte Carlo search with determinization.

    For a normal turn, ``n_sims`` simulations are spread evenly (round-robin) over the distinct legal options.
    Each simulation re-samples what this player cannot see (``env.determinize``), forces the candidate option,
    plays the rest of the game with the rollout policy for every player, and records this player's final score
    margin (``objective="margin"``) or win share (``objective="win"``). The option with the best mean is played.

    Extension points for the project: other rollout policies (ROLLOUT_POLICIES), bandit allocation instead of
    round-robin, or a full MCTS tree. The rare Babylon/Halicarnassus extra decisions use the greedy heuristic.
    """

    name = "mc"

    def __init__(self, n_sims=100, rollout="random", objective="margin", seed=None):
        super().__init__(seed)
        if objective not in ("margin", "win"):
            raise ValueError("objective must be 'margin' or 'win'")
        if rollout not in ROLLOUT_POLICIES:
            raise ValueError("unknown rollout {!r}; choose from {}".format(rollout, sorted(ROLLOUT_POLICIES)))
        self.n_sims = int(n_sims)
        self.rollout = rollout
        self.objective = objective
        self.fallback = HeuristicAgent(seed=seed)

    def reseed(self, seed):
        super().reseed(seed)
        self.fallback.reseed(seed)

    def _outcome(self, sim, seat):
        scores = sim.scores()
        if self.objective == "margin":
            return scores[seat] - max(s for other, s in scores.items() if other != seat)
        return sim.results()[seat]["win_share"]

    def simulate(self, env, seat, option_index, n_options):
        """One determinized playout after forcing `option_index` for `seat` this turn (None if no sample could be
        drawn that is consistent with what the seat has seen)."""
        try:
            sim = env.determinize(seat, self.rng)
        except InconsistentWorld:
            return None
        rollout = ROLLOUT_POLICIES[self.rollout](self.rng)
        forced = [False]

        def chooser(game, s, options, kind):
            if s == seat and kind == "turn" and not forced[0]:
                forced[0] = True
                if len(options) != n_options:
                    raise RuntimeError("determinized options differ from the real ones")
                return option_index
            return rollout(game, s, options, kind)

        sim.play_game(chooser)
        return self._outcome(sim, seat)

    def candidates(self, options):
        """Indices of distinct options (identical card name + action + cost are merged)."""
        seen, out = set(), []
        for i, option in enumerate(options):
            key = (option.card.name, option.action, option.left, option.right)
            if key not in seen:
                seen.add(key)
                out.append(i)
        return out

    def choose(self, env, seat, options, kind):
        if len(options) == 1:
            return 0
        if kind != "turn":
            return self.fallback.choose(env, seat, options, kind)
        candidates = self.candidates(options)
        totals = np.zeros(len(candidates))
        counts = np.zeros(len(candidates))
        for i in range(max(self.n_sims, len(candidates))):
            c = i % len(candidates)
            outcome = self.simulate(env, seat, candidates[c], len(options))
            if outcome is None:
                continue
            totals[c] += outcome
            counts[c] += 1
        if not counts.any():
            return self.fallback.choose(env, seat, options, kind)
        means = np.divide(totals, counts, out=np.full(len(candidates), -np.inf), where=counts > 0)
        best = np.flatnonzero(means >= means.max() - 1e-9)
        return int(candidates[int(self.rng.choice(list(best)))])

    def __repr__(self):
        return "MonteCarloAgent(n_sims={}, rollout={!r}, objective={!r})".format(
            self.n_sims, self.rollout, self.objective
        )
