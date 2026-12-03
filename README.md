# AI agents for 7 Wonders (COGS 188)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
python -m pytest                # run the tests
```

## Commands

Run from the repo root with the venv active. Every script also accepts `--help`.

### Watch one game

```bash
python scripts/watch_game.py
python scripts/watch_game.py --agents mc:n_sims=50 greedy random --seed 7
```

| Option | Default | Description |
|---|---|---|
| `--agents` | `mc:n_sims=50 greedy random` | One agent per seat (number of agents = number of players) |
| `--seed` | `42` | Which deal to play |

### Run a tournament

```bash
# Round robin: every ordered pair, 1 copy of A vs (players - 1) copies of B
python scripts/run_tournament.py --agents random greedy mc:n_sims=100 --players 3 --seeds 100 --out results/rr_3p

# Mixed: all agents at one table (number of agents must equal --players)
python scripts/run_tournament.py --mode mixed --agents random greedy tuned mc:n_sims=100 --players 4 --seeds 200
```

| Option | Default | Description |
|---|---|---|
| `--agents` | required | Agent specs |
| `--mode` | `round-robin` | `round-robin` or `mixed` |
| `--players` | `3` | Players per game (3-7) |
| `--seeds` | `50` | Deals per matchup (each played once per seat rotation) |
| `--seed-base` | `0` | First seed |
| `--processes` | CPU count - 1 | Parallel worker processes |
| `--sides` | `random` | Wonder board side: `random`, `A` or `B` |
| `--log-decisions` | off | Also save `decisions.csv.gz` (one row per decision) |
| `--out` | `results/<mode>_<players>p` | Output folder (`players.csv`, `summary.csv`, `config.json`) |

### Tune the heuristic with simulated annealing

```bash
python scripts/tune_annealing.py --iters 150 --games 40 --opponents random greedy
```

Writes `results/annealing/best_weights.json`, which the `tuned` agent loads. Run this before using `tuned`.

| Option | Default | Description |
|---|---|---|
| `--iters` | `150` | Annealing steps |
| `--games` | `40` | Tuning deals per evaluation (× seat rotations) |
| `--opponents` | `random greedy` | Agents that fill the other seats |
| `--t0` | `2.0` | Starting temperature |
| `--cooling` | `0.97` | Temperature multiplier per step |
| `--step` | `0.2` | Std of the Gaussian step on each weight |
| `--fixed` | `points` | Weights that are not changed |
| `--start` | hand-set weights | JSON file with starting weights |
| `--seed` | `0` | Seed for the annealing proposals |
| `--processes` | CPU count - 1 | Parallel worker processes |
| `--sides` | `random` | Wonder board side: `random`, `A` or `B` |
| `--out` | `results/annealing` | Output folder (`trace.csv`, `best_weights.json`) |

### Check engine fairness

With the same agent in every seat, each seat should win about 1/N of games.

```bash
python scripts/check_fairness.py --players 3 4 5 --seeds 3000
```

| Option | Default | Description |
|---|---|---|
| `--players` | `3` | One or more player counts |
| `--seeds` | `2000` | Games per player count |
| `--agent` | `random` | Agent in every seat |
| `--processes` | CPU count - 1 | Parallel worker processes |
| `--out` | none | Optional CSV path for the per-seat table |

### Benchmark speed

```bash
python scripts/benchmark.py
python scripts/benchmark.py --budgets 25 50 100 200
```

| Option | Default | Description |
|---|---|---|
| `--players` | `3 4 5 6 7` | Player counts to time |
| `--budgets` | `25 50 100 200` | Monte Carlo simulations per move to time |
| `--games` | `3` | Games per search-agent measurement |

## Agents

An agent spec is `name` or `name:key=value,...`, for example `mc:n_sims=200,objective=win`.

| Name | Agent | Parameters |
|---|---|---|
| `random` | Random legal moves (7Wonder-RL-Lib's `RandomAI`) | none |
| `rulebased` | Rule-based player (7Wonder-RL-Lib's `RuleBasedAI`) | none |
| `greedy` | One-step look-ahead with hand-set feature weights (`HeuristicAgent`) | `weights` (JSON path) |
| `tuned` | `greedy` with simulated-annealing weights | `weights` (default `results/annealing/best_weights.json`) |
| `mc` | Flat Monte Carlo search with determinization (`MonteCarloAgent`) | `n_sims` (default `100`), `objective` (`margin` or `win`), `rollout` (`random`) |

## Layout

| Path | Contents |
|---|---|
| `SevenWondersEnv/SevenWonEnv/` | Game engine and card data (fork of [7Wonder-RL-Lib](https://github.com/MirrorCraze/7Wonder-RL-Lib)) |
| `wonders/agents/` | Agents and the agent registry |
| `wonders/features.py` | Board features and hand-set weights for the heuristic |
| `wonders/simulate.py` | Plays one seeded game |
| `wonders/tournament.py` | Tournament scheduling and parallel running |
| `wonders/metrics.py` | Win rate, mean score, score margin, time per move (with 95% CIs) |
| `scripts/` | Command-line scripts |
| `tests/` | Tests |
| `results/` | Tournament output |
