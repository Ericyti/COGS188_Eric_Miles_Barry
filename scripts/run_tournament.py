"""Run a tournament and save players.csv, summary.csv, paired.csv, config.json (and optionally decisions.csv.gz).

Examples (from the repo root, with the virtualenv active):
  # head-to-head round robin at 3 players on development deals: every ordered pair, 1 copy of A vs 2 copies of B
  python scripts/run_tournament.py --agents random greedy mc:n_sims=50 --players 3 --seeds 50

  # all agents at one table (len(agents) must equal --players)
  python scripts/run_tournament.py --mode mixed --agents random greedy tuned mc:n_sims=50 --players 4 --seeds 100

  # final evaluation: held-out deals, only with the settings fixed by scripts/freeze.py
  python scripts/run_tournament.py --seed-set eval --frozen results/FROZEN.json --agents random greedy tuned mc:n_sims=200

Each seed is one deal; every lineup is played on the same deals and rotated through every seat. Deals come from
the chosen seed set (see wonders/tournament.py); --seed-set eval refuses to run unless the code, the tuned weights
and the Monte Carlo setting match results/FROZEN.json.
"""
import argparse
import sys
import time

from wonders.metrics import format_paired, format_summary, paired, summarize
from wonders.provenance import check_frozen, provenance
from wonders.tournament import SEED_SETS, default_processes, round_robin_matchups, run_jobs, save, schedule


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", nargs="+", required=True, help="agent specs, e.g. random greedy mc:n_sims=100")
    parser.add_argument("--mode", choices=["round-robin", "mixed"], default="round-robin")
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=50, help="deals per matchup (each played once per seat rotation)")
    parser.add_argument("--seed-set", choices=sorted(SEED_SETS), default="dev", help="which range of deals to use")
    parser.add_argument("--frozen", default=None, help="FROZEN.json written by scripts/freeze.py (required for eval)")
    parser.add_argument("--descriptive", action="store_true",
                        help="with --frozen: allow Monte Carlo settings other than the frozen one (budget curves)")
    parser.add_argument("--processes", type=int, default=default_processes())
    parser.add_argument("--sides", choices=["random", "A", "B"], default="random")
    parser.add_argument("--log-decisions", action="store_true", help="also save one row per decision")
    parser.add_argument("--out", default=None, help="output folder (default results/<seed set>/<mode>_<players>p)")
    args = parser.parse_args(argv)

    if args.mode == "mixed":
        if len(args.agents) != args.players:
            parser.error("mixed mode needs exactly --players agents (got {})".format(len(args.agents)))
        matchups = {"mixed": list(args.agents)}
    else:
        if len(args.agents) < 2:
            parser.error("round-robin needs at least two agents")
        matchups = round_robin_matchups(args.agents, args.players)

    frozen = None
    if args.seed_set == "eval" and not args.frozen:
        parser.error("--seed-set eval needs --frozen results/FROZEN.json (run scripts/freeze.py first)")
    if args.frozen:
        frozen = check_frozen(args.frozen, args.agents, allow_other_mc=args.descriptive)
    seed_base = SEED_SETS[args.seed_set]
    jobs = schedule(matchups, args.seeds, seed_base)
    print("{} matchup(s) x {} {} deals x {} rotations = {} games on {} process(es)".format(
        len(matchups), args.seeds, args.seed_set, args.players, len(jobs), args.processes))
    start = time.perf_counter()
    players, decisions = run_jobs(jobs, args.processes, args.log_decisions, args.sides)
    out_dir = args.out or "results/{}/{}_{}p".format(args.seed_set, args.mode.replace("-", "_"), args.players)
    config = {
        **vars(args),
        "argv": sys.argv,
        "seed_range": [seed_base, seed_base + args.seeds - 1],
        "seconds": round(time.perf_counter() - start, 1),
        "frozen": frozen,
        "provenance": provenance(args.agents),
    }
    save(out_dir, players, decisions, config=config)  # raw data first, so a summary error cannot lose a long run
    summary = summarize(players)
    pairs = paired(players)
    out = save(out_dir, players, summary=summary, paired=pairs)
    print()
    print(format_summary(summary))
    if args.mode == "mixed" and len(pairs):
        print("\nPaired differences (same games, clustered by deal):")
        print(format_paired(pairs))
    print("\nsaved to {}".format(out))


if __name__ == "__main__":
    main()
