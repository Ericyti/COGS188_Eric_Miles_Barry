"""Tune the heuristic agent's weights with simulated annealing (Kirkpatrick et al., 1983).

f(w) = mean score margin of HeuristicAgent(w) over K deals against the given opponents, every deal played once
per seat rotation. The same tuning deals (seeds from TUNING_SEED_BASE, disjoint from evaluation seeds) are used
for every candidate, so differences between candidates are not just deal luck.

Each step adds Gaussian noise to the weights; a worse candidate is accepted with probability
exp((f(w') - f(w)) / T), and T is multiplied by --cooling after every step. The "points" weight is held at 1
because scaling all weights by a positive constant does not change the agent's choices.

  python scripts/tune_annealing.py --iters 150 --games 40 --opponents random greedy
Outputs (in --out): trace.csv (one row per step) and best_weights.json (load with the "tuned" agent).
"""
import argparse
import json
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from wonders.features import DEFAULT_WEIGHTS, FEATURE_NAMES
from wonders.tournament import TUNING_SEED_BASE, default_processes, run_jobs, schedule


def evaluate(weights, path, opponents, n_deals, pool, sides):
    with open(path, "wt", encoding="utf-8") as f:
        json.dump({"weights": weights}, f)
    spec = "tuned:weights={}".format(Path(path).as_posix())
    jobs = schedule({"candidate": [spec, *opponents]}, n_deals, TUNING_SEED_BASE)
    players, _ = run_jobs(jobs, pool=pool, progress=False, sides=sides)
    return float(players.loc[players["agent"] == spec, "margin"].mean())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--games", type=int, default=40, help="K: tuning deals per evaluation (x seat rotations)")
    parser.add_argument("--opponents", nargs="+", default=["random", "greedy"], help="fills the other seats")
    parser.add_argument("--t0", type=float, default=2.0, help="starting temperature (in points of margin)")
    parser.add_argument("--cooling", type=float, default=0.97)
    parser.add_argument("--step", type=float, default=0.2, help="std of the Gaussian step on each weight")
    parser.add_argument("--fixed", nargs="*", default=["points"], help="weights that are not changed")
    parser.add_argument("--start", default=None, help="JSON file with starting weights (default: hand-set weights)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the annealing proposals")
    parser.add_argument("--processes", type=int, default=default_processes())
    parser.add_argument("--sides", choices=["random", "A", "B"], default="random")
    parser.add_argument("--out", default="results/annealing")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    tunable = [name for name in FEATURE_NAMES if name not in args.fixed]
    current = dict(DEFAULT_WEIGHTS)
    if args.start:
        with open(args.start, "rt", encoding="utf-8") as f:
            current.update(json.load(f).get("weights", {}))
    n_players = 1 + len(args.opponents)
    print("tuning {} at {} players: {} deals x {} rotations per evaluation".format(
        tunable, n_players, args.games, n_players))

    with Pool(max(1, args.processes)) as pool:
        def f(weights):
            return evaluate(weights, out / "candidate.json", args.opponents, args.games, pool, args.sides)

        start = time.perf_counter()
        f_current = f(current)
        best, f_best = dict(current), f_current
        temperature = args.t0
        trace = [{"iter": 0, "temperature": temperature, "f_candidate": f_current, "f_current": f_current,
                  "f_best": f_best, "accepted": True, **current}]
        print("iter   0  f(start) = {:+.2f}".format(f_current))
        for it in range(1, args.iters + 1):
            candidate = dict(current)
            for name in tunable:
                candidate[name] = current[name] + rng.gauss(0.0, args.step)
            f_candidate = f(candidate)
            delta = f_candidate - f_current
            accepted = delta >= 0 or rng.random() < math.exp(delta / max(temperature, 1e-9))
            if accepted:
                current, f_current = candidate, f_candidate
            if f_current > f_best:
                best, f_best = dict(current), f_current
            trace.append({"iter": it, "temperature": temperature, "f_candidate": f_candidate, "f_current": f_current,
                          "f_best": f_best, "accepted": accepted, **candidate})
            print("iter {:3d}  T={:.3f}  f(candidate)={:+.2f}  f(current)={:+.2f}  best={:+.2f}  {}  ({:.0f}s)".format(
                it, temperature, f_candidate, f_current, f_best, "accept" if accepted else "reject",
                time.perf_counter() - start), flush=True)
            temperature *= args.cooling
            pd.DataFrame(trace).to_csv(out / "trace.csv", index=False)
            with open(out / "best_weights.json", "wt", encoding="utf-8") as fh:
                json.dump({"weights": best, "f_best": f_best, "tuning_seed_base": TUNING_SEED_BASE,
                           "config": vars(args)}, fh, indent=2)
    (out / "candidate.json").unlink(missing_ok=True)
    print("\nbest f = {:+.2f}; weights saved to {}".format(f_best, out / "best_weights.json"))
    print(json.dumps({k: round(v, 3) for k, v in best.items()}, indent=2))
    print("Evaluate on fresh seeds, e.g.: python scripts/run_tournament.py --agents tuned:weights={} greedy random"
          .format((out / "best_weights.json").as_posix()))


if __name__ == "__main__":
    main()
