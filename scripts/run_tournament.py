"""Run a tournament and save players.csv, summary.csv (and optionally decisions.csv.gz).

Examples (from the repo root, with the virtualenv active):
  # head-to-head round robin at 3 players: every ordered pair, 1 copy of A vs 2 copies of B
  python scripts/run_tournament.py --agents random greedy mc:n_sims=50 --players 3 --seeds 50

  # all agents at one table (len(agents) must equal --players)
  python scripts/run_tournament.py --mode mixed --agents random greedy tuned mc:n_sims=50 --players 4 --seeds 100

Each seed is one deal; every lineup is played on the same deals and rotated through every seat.
"""
import argparse
import sys
import time

from wonders.metrics import format_summary, summarize
from wonders.tournament import (
    EVAL_SEED_BASE,
    default_processes,
    round_robin_matchups,
    run_jobs,
    save,
    schedule,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", nargs="+", required=True, help="agent specs, e.g. random greedy mc:n_sims=100")
    parser.add_argument("--mode", choices=["round-robin", "mixed"], default="round-robin")
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=50, help="deals per matchup (each played once per seat rotation)")
    parser.add_argument("--seed-base", type=int, default=EVAL_SEED_BASE)
    parser.add_argument("--processes", type=int, default=default_processes())
    parser.add_argument("--sides", choices=["random", "A", "B"], default="random")
    parser.add_argument("--log-decisions", action="store_true", help="also save one row per decision")
    parser.add_argument("--out", default=None, help="output folder (default results/<mode>_<players>p)")
    args = parser.parse_args(argv)

    if args.mode == "mixed":
        if len(args.agents) != args.players:
            parser.error("mixed mode needs exactly --players agents (got {})".format(len(args.agents)))
        matchups = {"mixed": list(args.agents)}
    else:
        if len(args.agents) < 2:
            parser.error("round-robin needs at least two agents")
        matchups = round_robin_matchups(args.agents, args.players)

    jobs = schedule(matchups, args.seeds, args.seed_base)
    print("{} matchup(s) x {} deals x {} rotations = {} games on {} process(es)".format(
        len(matchups), args.seeds, args.players, len(jobs), args.processes))
    start = time.perf_counter()
    players, decisions = run_jobs(jobs, args.processes, args.log_decisions, args.sides)
    out_dir = args.out or "results/{}_{}p".format(args.mode.replace("-", "_"), args.players)
    config = {**vars(args), "argv": sys.argv, "seconds": round(time.perf_counter() - start, 1)}
    save(out_dir, players, decisions, config=config)  # raw data first, so a summary error cannot lose a long run
    summary = summarize(players)
    out = save(out_dir, players, summary=summary)
    print()
    print(format_summary(summary))
    print("\nsaved to {}".format(out))


if __name__ == "__main__":
    main()
