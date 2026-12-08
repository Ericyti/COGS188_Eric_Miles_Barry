"""Controlled timing: one process, nothing else scheduled by this script, the agent in seat 1 and random players
in the other seats, on the benchmark deals. Reports mean milliseconds per decision with a 95% t interval over
games, and the engine's speed (random self-play). Tournament time-per-move columns are wall-clock times measured
while many games run in parallel; use this script's numbers for latency claims (they are still specific to the
machine recorded in the config).

  python scripts/benchmark.py --players 4 --agents greedy tuned mc:n_sims=25 mc:n_sims=100 --out results/final/benchmark.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from SevenWonEnv.envs.SevenWonderEnv import SevenWonderEnv
from SevenWonEnv.envs.mainGameEnv.Personality import RandomAI
from wonders.provenance import provenance
from wonders.simulate import play_game
from wonders.stats import cluster_ci
from wonders.tournament import SEED_SETS


def time_random_games(n, games, base):
    per_game = []
    for k in range(games):
        start = time.perf_counter()
        env = SevenWonderEnv(player=n, seed=base + k)
        env.setPersonality([RandomAI] * n)
        env.play_game()
        per_game.append((time.perf_counter() - start) * 1000)
    return per_game


def time_agent(spec, n, games, base):
    per_game = []
    for k in range(games):
        players, _ = play_game([spec] + ["random"] * (n - 1), seed=base + k)
        per_game.append(players[0]["seconds_per_move"] * 1000)
    return per_game


def row(kind, agent, n, values):
    mean, lo, hi = cluster_ci(values, list(range(len(values))))
    return {"measure": kind, "agent": agent, "n_players": n, "games": len(values), "mean_ms": mean,
            "mean_ms_lo": lo, "mean_ms_hi": hi, "min_ms": min(values), "max_ms": max(values)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--players", type=int, nargs="+", default=[4])
    parser.add_argument("--agents", nargs="+", default=["greedy", "tuned", "mc:n_sims=25", "mc:n_sims=100"])
    parser.add_argument("--games", type=int, default=10, help="games per measurement")
    parser.add_argument("--engine-games", type=int, default=200, help="random self-play games per player count")
    parser.add_argument("--out", default=None, help="CSV path (a _config.json is written beside it)")
    args = parser.parse_args(argv)

    base = SEED_SETS["benchmark"]
    rows = []
    for n in args.players:
        rows.append(row("ms per random self-play game", "random x{}".format(n), n,
                        time_random_games(n, args.engine_games, base)))
        print(rows[-1], flush=True)
        for spec in args.agents:
            rows.append(row("ms per decision (seat 1)", spec, n, time_agent(spec, n, args.games, base)))
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False, float_format=lambda x: "{:.2f}".format(x)))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        config = {**vars(args), "argv": sys.argv, "seed_base": base, "processes": 1,
                  "provenance": provenance(args.agents)}
        out.with_name(out.stem + "_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
