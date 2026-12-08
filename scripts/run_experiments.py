"""Re-run every experiment behind results/ with the current engine and agents, in a fixed order.

    python scripts/run_experiments.py                    # every stage, in order (a few hours on 16 cores)
    python scripts/run_experiments.py dev freeze          # only some stages
    python scripts/run_experiments.py --dry-run           # print the commands without running them

Stages (each step is one script call, so any result can be reproduced with the printed command):
  tests      the test suite (rules, hidden-information sampler, world checks, metrics, the engine's allTests)
  engine     seat fairness with random players on the fairness deals          -> results/engine/
  annealing  annealing settings grid on tuning deals, chosen on validation deals -> results/annealing/
  dev        smoke test, 3-player pilot with decision logs, Monte Carlo budget sweep on dev deals -> results/dev/
  freeze     fix the Monte Carlo budget (rule in scripts/freeze.py) and the tuned weights -> results/FROZEN.json
  final      held-out evaluation on eval deals with the frozen settings          -> results/final/
             (round robins at 3-7 players, the 4-player mixed table, and a descriptive budget curve)
  benchmark  single-process timing on benchmark deals                           -> results/final/benchmark_*.csv
Output is echoed and appended to results/run_experiments.log. Workers default to CPU count - 1.
Do not pool results from different folders that reuse deals (e.g. dev and final budget sweeps).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAYER_COUNTS = [str(n) for n in range(3, 8)]
BUDGETS = [25, 50, 100, 200, 400, 800]
TOURNAMENT = "scripts/run_tournament.py"
FROZEN = "results/FROZEN.json"


def frozen_mc(dry):
    path = ROOT / FROZEN
    if not path.exists():
        if dry:
            return "<frozen mc spec>"
        sys.exit("{} is missing: run the freeze stage first".format(FROZEN))
    return json.loads(path.read_text(encoding="utf-8"))["mc_spec"]


def stage(name, dry=False):
    if name == "tests":
        return [["-m", "pytest", "-q", "-p", "no:cacheprovider"]]
    if name == "engine":
        return [["scripts/check_fairness.py", "--players", *PLAYER_COUNTS, "--seeds", "3000",
                 "--out", "results/engine/fairness_random.csv"]]
    if name == "annealing":
        return [["scripts/anneal_grid.py", "--out", "results/annealing"]]
    if name == "dev":
        dev = ["--seed-set", "dev"]
        return [
            [TOURNAMENT, "--agents", "random", "greedy", "--players", "3", "--seeds", "10", *dev,
             "--out", "results/dev/first_tournament"],
            [TOURNAMENT, "--agents", "random", "greedy", "mc:n_sims=50", "--players", "3", "--seeds", "30", *dev,
             "--log-decisions", "--out", "results/dev/pilot_3p"],
        ] + [
            [TOURNAMENT, "--mode", "mixed", "--agents", "mc:n_sims={}".format(b), "greedy", "greedy", "greedy",
             "--players", "4", "--seeds", "30", *dev, "--out", "results/dev/mc_budget/n_sims_{}".format(b)]
            for b in BUDGETS
        ]
    if name == "freeze":
        return [["scripts/freeze.py", "--force"]]
    if name == "final":
        mc = frozen_mc(dry)
        final = ["--seed-set", "eval", "--frozen", FROZEN]
        return (
            [[TOURNAMENT, "--agents", "random", "greedy", "tuned", "--players", n, "--seeds", "100", *final,
              "--out", "results/final/heuristic_rr_{}p".format(n)] for n in PLAYER_COUNTS]
            + [[TOURNAMENT, "--agents", "random", "greedy", "tuned", mc, "--players", n, "--seeds", "20", *final,
                "--log-decisions", "--out", "results/final/round_robin_{}p".format(n)] for n in PLAYER_COUNTS]
            + [[TOURNAMENT, "--mode", "mixed", "--agents", "random", "greedy", "tuned", mc, "--players", "4",
                "--seeds", "200", *final, "--log-decisions", "--out", "results/final/mixed_4p"]]
            + [[TOURNAMENT, "--mode", "mixed", "--agents", "mc:n_sims={}".format(b), "greedy", "greedy", "greedy",
                "--players", "4", "--seeds", "50", *final, "--descriptive",
                "--out", "results/final/mc_budget/n_sims_{}".format(b)] for b in BUDGETS]
        )
    if name == "benchmark":
        mc = frozen_mc(dry)
        return [
            ["scripts/benchmark.py", "--players", "4", "--agents", "greedy", "tuned",
             *["mc:n_sims={}".format(b) for b in BUDGETS], "--out", "results/final/benchmark_4p.csv"],
            ["scripts/benchmark.py", "--players", "3", "5", "6", "7", "--agents", "greedy", "tuned", mc,
             "--out", "results/final/benchmark_frozen_mc.csv"],
        ]
    raise KeyError(name)


STAGES = ["tests", "engine", "annealing", "dev", "freeze", "final", "benchmark"]


def main(argv):
    dry = "--dry-run" in argv
    names = [a for a in argv if not a.startswith("--")] or list(STAGES)
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        sys.exit("unknown stage(s) {}; choose from {}".format(unknown, STAGES))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "SevenWondersEnv"), env.get("PYTHONPATH", "")])
    env["PYTHONUNBUFFERED"] = "1"
    (ROOT / "results").mkdir(exist_ok=True)
    log_path = ROOT / "results" / "run_experiments.log"
    start = time.time()
    with open(os.devnull if dry else log_path, "a", encoding="utf-8") as log:  # dry runs are not logged
        def say(line):
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        say("=== {}  stages: {}{}".format(time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(names),
                                        "  (dry run)" if dry else ""))
        for name in names:
            steps = stage(name, dry)  # built when the stage starts, so "final" reads the freshly frozen settings
            for i, cmd in enumerate(steps, 1):
                say("--- [{} {}/{}] python {}".format(name, i, len(steps), " ".join(cmd)))
                if dry:
                    continue
                t0 = time.time()
                proc = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                for line in proc.stdout:
                    say(line.rstrip())
                if proc.wait() != 0:
                    say("!!! step failed (exit code {}); stopping".format(proc.returncode))
                    sys.exit(proc.returncode)
                say("--- done in {:.0f}s".format(time.time() - t0))
        say("=== ALL DONE in {:.0f} min".format((time.time() - start) / 60))


if __name__ == "__main__":
    main(sys.argv[1:])
