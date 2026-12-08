"""Simulated-annealing settings compared, as the proposal plans (starting temperature, cooling rate, step size, K).

Runs scripts/tune_annealing.py for every combination of the given settings (default: a 2^4 factorial around the
original t0=2, cooling=0.97, step=0.2, K=40), each on the tuning deals with the same proposal seed. Every run's best
weights, and the hand-set weights for reference, are then played on separate validation deals against the same
opponents. The run with the highest validation mean margin is selected; its weights are copied to
<out>/best_weights.json (what the "tuned" agent loads) together with the selection record.

  python scripts/anneal_grid.py                       # full grid (about 10 minutes on 16 cores)
  python scripts/anneal_grid.py --t0 2 --cooling 0.97 --step 0.2 --games 40    # a single configuration
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import pandas as pd

from wonders.features import DEFAULT_WEIGHTS
from wonders.provenance import provenance, sha256_file
from wonders.stats import cluster_ci, win_rate_interval
from wonders.tournament import SEED_SETS, default_processes, run_jobs, schedule

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_annealing  # noqa: E402


def label(t0, cooling, step, games):
    return "t0={:g}_cooling={:g}_step={:g}_K={}".format(t0, cooling, step, games)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--t0", type=float, nargs="+", default=[1.0, 4.0])
    parser.add_argument("--cooling", type=float, nargs="+", default=[0.95, 0.99])
    parser.add_argument("--step", type=float, nargs="+", default=[0.1, 0.3])
    parser.add_argument("--games", type=int, nargs="+", default=[20, 40], help="K: tuning deals per evaluation")
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--opponents", nargs="+", default=["random", "greedy"])
    parser.add_argument("--validation-deals", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0, help="proposal seed shared by every run")
    parser.add_argument("--processes", type=int, default=default_processes())
    parser.add_argument("--out", default="results/annealing")
    args = parser.parse_args(argv)

    out = Path(args.out)
    (out / "grid").mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    runs = []
    combos = list(itertools.product(args.t0, args.cooling, args.step, args.games))
    for i, (t0, cooling, step, games) in enumerate(combos, 1):
        name = label(t0, cooling, step, games)
        print("=== [{}/{}] {}".format(i, len(combos), name), flush=True)
        run_dir = out / "grid" / name
        _, f_best = tune_annealing.main([
            "--iters", str(args.iters), "--games", str(games), "--t0", str(t0), "--cooling", str(cooling),
            "--step", str(step), "--seed", str(args.seed), "--processes", str(args.processes),
            "--opponents", *args.opponents, "--print-every", "25", "--out", str(run_dir)])
        runs.append({"label": name, "t0": t0, "cooling": cooling, "step": step, "K": games,
                     "tuning_games": (args.iters + 1) * games * (1 + len(args.opponents)),
                     "tuning_f_best": f_best, "weights_file": (run_dir / "best_weights.json").as_posix()})

    hand = out / "grid" / "hand_set_weights.json"
    hand.write_text(json.dumps({"weights": DEFAULT_WEIGHTS}, indent=2), encoding="utf-8")
    candidates = runs + [{"label": "hand-set (reference)", "weights_file": hand.as_posix()}]
    specs = {c["label"]: "tuned:weights={}".format(c["weights_file"]) for c in candidates}
    jobs = []
    for c in candidates:
        for job in schedule({c["label"]: [specs[c["label"]], *args.opponents]}, args.validation_deals,
                            SEED_SETS["validation"]):
            jobs.append(job)
    print("=== validation: {} candidates x {} deals x {} rotations".format(
        len(candidates), args.validation_deals, 1 + len(args.opponents)), flush=True)
    players, _ = run_jobs(jobs, args.processes)
    players.to_csv(out / "validation_players.csv", index=False)
    rows = []
    for c in candidates:
        mine = players[(players["matchup"] == c["label"]) & (players["agent"] == specs[c["label"]])]
        margin, lo, hi = cluster_ci(mine["margin"], mine["seed"])
        rate, rlo, rhi, _ = win_rate_interval(mine["win_share"], mine["seed"])
        rows.append({**c, "validation_margin": margin, "validation_margin_lo": lo, "validation_margin_hi": hi,
                     "validation_win_rate": rate, "validation_win_rate_lo": rlo, "validation_win_rate_hi": rhi})
    table = pd.DataFrame(rows)
    table.to_csv(out / "grid_summary.csv", index=False)
    grid = table[table["label"] != "hand-set (reference)"]
    chosen = grid.loc[grid["validation_margin"].idxmax()]
    with open(chosen["weights_file"], "rt", encoding="utf-8") as f:
        record = json.load(f)
    record["selection"] = {
        "rule": "highest mean margin on the validation deals among the grid runs",
        "chosen": chosen["label"],
        "validation_margin": float(chosen["validation_margin"]),
        "validation_seed_range": [SEED_SETS["validation"], SEED_SETS["validation"] + args.validation_deals - 1],
        "opponents": args.opponents,
        "grid": vars(args),
        "argv": sys.argv,
        "seconds": round(time.perf_counter() - start, 1),
        "provenance": provenance(args.opponents),
    }
    (out / "best_weights.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(table[["label", "tuning_f_best", "validation_margin", "validation_margin_lo", "validation_margin_hi",
                 "validation_win_rate"]].to_string(index=False, float_format=lambda x: "{:+.2f}".format(x)))
    print("\nselected {} (validation margin {:+.2f}); weights -> {} (sha256 {})".format(
        chosen["label"], chosen["validation_margin"], out / "best_weights.json",
        sha256_file(out / "best_weights.json")[:12]))


if __name__ == "__main__":
    main()
