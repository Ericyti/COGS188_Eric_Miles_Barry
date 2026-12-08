"""Agent registry.

Agents are described by spec strings so they can be given on the command line and sent to worker processes:
``"name"`` or ``"name:key=value,key=value"``, e.g. ``"mc:n_sims=200"`` or ``"tuned:weights=results/sa/best_weights.json"``.
"""
import ast
import os

from SevenWonEnv.envs.mainGameEnv.Personality import RandomAI, RuleBasedAI
from wonders.agents.base import Agent
from wonders.agents.heuristic import HeuristicAgent, load_weights
from wonders.agents.montecarlo import MonteCarloAgent

DEFAULT_TUNED_WEIGHTS = "results/annealing/best_weights.json"


def _tuned(weights=DEFAULT_TUNED_WEIGHTS, **kwargs):
    if not os.path.exists(weights):
        raise FileNotFoundError("{} not found: run scripts/anneal_grid.py (or the 'annealing' stage of "
                                "scripts/run_experiments.py) first".format(weights))
    return HeuristicAgent(weights=weights, **kwargs)


AGENTS = {
    "random": RandomAI,  # 7Wonder-RL-Lib's built-in random player (our baseline)
    "rulebased": RuleBasedAI,  # 7Wonder-RL-Lib's rule-based player (extra opponent, not in the proposal)
    "greedy": HeuristicAgent,  # one-step look-ahead with hand-set weights (our benchmark)
    "tuned": _tuned,  # same agent with simulated-annealing weights
    "mc": MonteCarloAgent,  # flat Monte Carlo with determinization
}


def parse_spec(spec):
    """'mc:n_sims=200,objective=win' -> ('mc', {'n_sims': 200, 'objective': 'win'})"""
    name, _, args = spec.partition(":")
    name = name.strip()
    if name not in AGENTS:
        raise ValueError("unknown agent {!r}; choose from {}".format(name, sorted(AGENTS)))
    kwargs = {}
    for part in filter(None, (p.strip() for p in args.split(","))):
        key, sep, raw = part.partition("=")
        if not sep:
            raise ValueError("bad agent argument {!r} in {!r} (expected key=value)".format(part, spec))
        try:
            kwargs[key.strip()] = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            kwargs[key.strip()] = raw.strip()  # bare strings such as file paths
    return name, kwargs


def make_agent(spec):
    name, kwargs = parse_spec(spec)
    return AGENTS[name](**kwargs)


__all__ = ["AGENTS", "Agent", "HeuristicAgent", "MonteCarloAgent", "load_weights", "make_agent", "parse_spec"]
