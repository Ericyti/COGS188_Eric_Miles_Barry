"""Fix every setting of the final evaluation before it is run, and record it in results/FROZEN.json.

Monte Carlo budget rule (decided before the corrected development runs were made, December 7, 2026):
  among the budgets in the development sweep (1 Monte Carlo agent vs 3 greedy agents, dev deals) whose wall-clock
  time per move in that sweep is at most --max-seconds-per-move, take the one with the highest mean score margin
  (ties: the smaller budget). The time cap keeps the final round robins affordable.
Tuned weights: results/annealing/best_weights.json as selected by scripts/anneal_grid.py on validation deals.

The record holds the source-code hash and the weights hash; scripts/run_tournament.py --seed-set eval refuses to
run if either has changed or if a Monte Carlo setting differs. Freezing refuses if final results already exist.

  python scripts/freeze.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from wonders.metrics import summarize
from wonders.provenance import provenance, sha256_file
from wonders.tournament import SEED_SETS

RULE = ("highest mean margin in the dev budget sweep among budgets whose time per move in that sweep is at most "
        "{} s (ties: smaller budget)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget-dir", default="results/dev/mc_budget")
    parser.add_argument("--max-seconds-per-move", type=float, default=1.0)
    parser.add_argument("--weights", default="results/annealing/best_weights.json")
    parser.add_argument("--final-dir", default="results/final")
    parser.add_argument("--out", default="results/FROZEN.json")
    parser.add_argument("--force", action="store_true", help="freeze even though final results exist")
    args = parser.parse_args(argv)

    final = Path(args.final_dir)
    if final.exists() and any(final.rglob("players.csv")) and not args.force:
        sys.exit("refusing to freeze: {} already holds final results (settings must be fixed before)".format(final))
    rows = []
    for folder in sorted(Path(args.budget_dir).glob("n_sims_*")):
        players = pd.read_csv(folder / "players.csv")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config.get("seed_set") != "dev":
            sys.exit("{} was not run on dev deals".format(folder))
        summary = summarize(players)
        mc = summary[summary["agent"].str.startswith("mc")].iloc[0]
        budget = int(re.search(r"n_sims=(\d+)", mc["agent"]).group(1))
        rows.append({"budget": budget, "mc_spec": mc["agent"], "games": int(mc["games"]), "deals": int(mc["deals"]),
                     "win_rate": mc["win_rate"], "win_rate_lo": mc["win_rate_lo"], "win_rate_hi": mc["win_rate_hi"],
                     "mean_margin": mc["mean_margin"], "mean_margin_lo": mc["mean_margin_lo"],
                     "mean_margin_hi": mc["mean_margin_hi"], "seconds_per_move": mc["seconds_per_move"],
                     "source_sha256": config["provenance"]["source_sha256"]})
    if not rows:
        sys.exit("no budget sweep found in {}".format(args.budget_dir))
    table = pd.DataFrame(rows).sort_values("budget", ignore_index=True)
    eligible = table[table["seconds_per_move"] <= args.max_seconds_per_move]
    if eligible.empty:
        sys.exit("no budget is within {} s per move".format(args.max_seconds_per_move))
    best = eligible["mean_margin"].max()
    chosen = eligible[eligible["mean_margin"] >= best - 1e-9].iloc[0]
    record_prov = provenance(["tuned", chosen["mc_spec"]])
    stale = sorted(set(table["source_sha256"]) - {record_prov["source_sha256"]})
    if stale:
        sys.exit("the budget sweep was run with different code (source hash {}); rerun it".format(stale[0][:12]))
    with open(args.weights, "rt", encoding="utf-8") as f:
        weights = json.load(f)
    frozen = {
        "mc_spec": chosen["mc_spec"],
        "mc_rule": RULE.format(args.max_seconds_per_move),
        "mc_budget_table": table.drop(columns="source_sha256").to_dict(orient="records"),
        "tuned_weights_path": args.weights,
        "tuned_weights_sha256": sha256_file(args.weights),
        "tuned_selection": weights.get("selection"),
        "source_sha256": record_prov["source_sha256"],
        "seed_sets": SEED_SETS,
        "argv": sys.argv,
        "provenance": record_prov,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(frozen, indent=2, default=float), encoding="utf-8")
    print(table.drop(columns="source_sha256").to_string(index=False, float_format=lambda x: "{:.3f}".format(x)))
    print("\nfrozen: {} ({}); tuned weights sha256 {}; source sha256 {}".format(
        frozen["mc_spec"], frozen["mc_rule"], frozen["tuned_weights_sha256"][:12], frozen["source_sha256"][:12]))
    print("saved to {}".format(args.out))


if __name__ == "__main__":
    main()
