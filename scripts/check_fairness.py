"""Engine sanity check: with the same agent in every seat, each seat should win about 1/N of games.

  python scripts/check_fairness.py --players 3 4 5 6 7 --seeds 3000 --out results/engine/fairness_random.csv

Every game is a different deal from the fairness seed set. Prints and saves, per seat, the win rate with a Wilson
95% interval and a Bonferroni-adjusted one (N seats per player count), and per player count a chi-square test
that all seats have the same expected win share. With many seats, a few unadjusted 95% misses are expected by
chance; the omnibus test and the adjusted intervals are the ones to read.
"""
import argparse
import json
import sys
from pathlib import Path

from wonders.metrics import fairness_tests, seat_win_rates
from wonders.provenance import provenance
from wonders.tournament import SEED_SETS, default_processes, run_jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--players", type=int, nargs="+", default=[3])
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--agent", default="random")
    parser.add_argument("--seed-set", choices=sorted(SEED_SETS), default="fairness")
    parser.add_argument("--processes", type=int, default=default_processes())
    parser.add_argument("--out", default=None, help="optional CSV path for the per-seat table")
    args = parser.parse_args(argv)

    base = SEED_SETS[args.seed_set]
    jobs = [
        {
            "agents": [args.agent] * n,
            "seed": base + k,
            "game_id": "{}p|{}".format(n, base + k),
            "extra": {"matchup": "{} x{}".format(args.agent, n), "rotation": 0},
        }
        for n in args.players
        for k in range(args.seeds)
    ]
    players, _ = run_jobs(jobs, args.processes)
    table = seat_win_rates(players)
    tests = fairness_tests(players)
    print(table.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))
    print("\n{} of {} seats outside their unadjusted 95% interval; {} outside the Bonferroni-adjusted one".format(
        int((~table["inside_95ci"]).sum()), len(table), int((~table["inside_bonferroni"]).sum())))
    print("\nChi-square test of equal seat win shares:")
    print(tests.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        tests.to_csv(out.with_name(out.stem + "_tests.csv"), index=False)
        players.to_csv(out.with_name(out.stem + "_players.csv"), index=False)
        config = {**vars(args), "argv": sys.argv, "seed_range": [base, base + args.seeds - 1],
                  "provenance": provenance([args.agent])}
        out.with_name(out.stem + "_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
