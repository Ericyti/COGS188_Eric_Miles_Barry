"""Engine sanity check: with the same agent in every seat, each seat should win about 1/N of games.

  python scripts/check_fairness.py --players 3 4 5 6 7 --seeds 2000
"""
import argparse
from pathlib import Path

from wonders.metrics import seat_win_rates
from wonders.tournament import EVAL_SEED_BASE, default_processes, run_jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--players", type=int, nargs="+", default=[3])
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--agent", default="random")
    parser.add_argument("--processes", type=int, default=default_processes())
    parser.add_argument("--out", default=None, help="optional CSV path for the per-seat table")
    args = parser.parse_args(argv)

    jobs = [
        {
            "agents": [args.agent] * n,
            "seed": EVAL_SEED_BASE + k,
            "game_id": "{}p|{}".format(n, k),
            "extra": {"matchup": "{} x{}".format(args.agent, n), "rotation": 0},
        }
        for n in args.players
        for k in range(args.seeds)
    ]
    players, _ = run_jobs(jobs, args.processes)
    table = seat_win_rates(players)
    table["inside_95ci"] = (table["win_rate"] - table["chance"]).abs() <= table["win_rate_ci"]
    print(table.to_string(index=False, float_format=lambda x: "{:.3f}".format(x)))
    outside = (~table["inside_95ci"]).sum()
    print("\n{} of {} seats outside their 95% CI of chance (expect about 5% by luck alone)".format(outside, len(table)))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
