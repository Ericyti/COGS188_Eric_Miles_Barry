# AI agents for 7 Wonders (COGS 188)

Random, greedy-heuristic, simulated-annealing-tuned and flat Monte Carlo agents for the base game of 7 Wonders
(3-7 players), compared in seeded simulated tournaments.

**This project is intended for academic research purposes only.** The code only runs inside our own simulated
environment; it has no interface to any online platform and was not tested against human players.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
python -m pytest                # run the tests
```

## Reproducing the results

```bash
python scripts/run_experiments.py              # every stage, in order (a few hours on 16 cores)
python scripts/run_experiments.py --dry-run    # list the exact commands
python scripts/run_experiments.py final        # one stage
```

| Stage | What it does | Deals (seed set) | Output |
|---|---|---|---|
| `tests` | Rules, hidden-information sampler, world checks, metrics | - | - |
| `engine` | Seat fairness: random players in every seat, 3,000 games per player count | fairness | `results/engine/` |
| `annealing` | Annealing settings grid (t0, cooling, step, K), each run tuned on tuning deals; the run with the best margin on validation deals becomes the `tuned` weights | tuning, validation | `results/annealing/` |
| `dev` | Smoke test, 3-player pilot with decision logs, Monte Carlo budget sweep (25-800 simulations) | dev | `results/dev/` |
| `freeze` | Fixes the Monte Carlo budget by a rule stated in `scripts/freeze.py` and records code and weights hashes | - | `results/FROZEN.json` |
| `final` | Round robins at 3-7 players (cheap agents: 100 deals; with Monte Carlo: 20 deals), the 4-player mixed table (200 deals), a descriptive budget curve (50 deals) | eval | `results/final/` |
| `benchmark` | Single-process time per decision with 95% intervals | benchmark | `results/final/benchmark_*.csv` |

Every run writes `config.json` with the command, the seed range, the git commit, a SHA-256 of the source code and
card data, the SHA-256 of any weights file, and Python/package versions.

### Seed protocol

Each purpose has its own range of deals, so no deal is used twice for different purposes
(`wonders/tournament.py`, `SEED_SETS`):

| Seed set | First seed | Used for |
|---|---|---|
| tuning | 1,000,000 | simulated-annealing objective |
| validation | 1,100,000 | choosing among annealing settings |
| dev | 4,000,000 | pilots, Monte Carlo budget sweep, any other setting choice |
| eval | 5,000,000 | final comparisons, only after `freeze` |
| fairness | 6,000,000 | engine seat-fairness check |
| benchmark | 7,000,000 | controlled timing |

`run_tournament.py --seed-set eval` refuses to run unless the source code, the tuned weights and the Monte Carlo
setting match `results/FROZEN.json`, and `freeze.py` refuses to run once final results exist.

**Do not pool result folders.** Folders that use the same seed set reuse the same deals (for example the dev and
final budget sweeps, or the round robins and the mixed table within a seed set), so pooling them does not add
independent evidence. `results/superseded/` holds results made before the December 7, 2026 fixes (see its
README); they must not be combined with anything else.

### How uncertainty is computed (`wonders/metrics.py`)

The unit of replication is the deal: every lineup plays the same deals, once per seat rotation, and an agent with
several seats in a game is averaged within that game first.

* Win rate: Wilson interval with a deal-clustered effective sample size, which stays inside [0, 1] and is never
  zero-width (also at 0% or 100%).
* Mean score, score margin, time per move: t intervals over deal means.
* `paired.csv`: differences between agents in the same games (win rate, score, margin), t intervals over deal
  means.
* Fairness: Wilson interval per seat (unadjusted and Bonferroni-adjusted for the N seats) and a chi-square test of
  equal seat win shares per player count.
* Tournament `seconds_per_move` is wall-clock time while many games run in parallel: fine for coarse cost
  comparisons. Latency claims should use `scripts/benchmark.py` (one process), on the machine recorded in its
  config.

## Commands

Run from the repo root with the venv active. Every script also accepts `--help`.

### Watch one game

```bash
python scripts/watch_game.py
python scripts/watch_game.py --agents mc:n_sims=50 greedy random --seed 7
```

### Run a tournament

```bash
# Round robin on dev deals: every ordered pair, 1 copy of A vs (players - 1) copies of B
python scripts/run_tournament.py --agents random greedy mc:n_sims=100 --players 3 --seeds 100

# Mixed: all agents at one table (number of agents must equal --players)
python scripts/run_tournament.py --mode mixed --agents random greedy tuned mc:n_sims=100 --players 4 --seeds 200
```

| Option | Default | Description |
|---|---|---|
| `--agents` | required | Agent specs |
| `--mode` | `round-robin` | `round-robin` or `mixed` |
| `--players` | `3` | Players per game (3-7) |
| `--seeds` | `50` | Deals per matchup (each played once per seat rotation) |
| `--seed-set` | `dev` | Which range of deals: `tuning`, `validation`, `dev`, `eval`, `fairness`, `benchmark` |
| `--frozen` | none | `results/FROZEN.json`; required for `--seed-set eval` |
| `--descriptive` | off | With `--frozen`: allow other Monte Carlo budgets (budget curves) |
| `--processes` | CPU count - 1 | Parallel worker processes |
| `--sides` | `random` | Wonder board side: `random`, `A` or `B` |
| `--log-decisions` | off | Also save `decisions.csv.gz` (one row per decision) |
| `--out` | `results/<seed set>/<mode>_<players>p` | Output folder |

Outputs: `players.csv` (one row per player per game), `summary.csv`, `paired.csv`, `config.json` and, with
`--log-decisions`, `decisions.csv.gz`.

### Tune the heuristic with simulated annealing

```bash
python scripts/anneal_grid.py                                   # settings grid + validation (the tuned agent)
python scripts/tune_annealing.py --iters 150 --games 40 --opponents random greedy --out results/sa_test
```

`anneal_grid.py` runs `tune_annealing.py` for every combination of `--t0` (default 1, 4), `--cooling` (0.95,
0.99), `--step` (0.1, 0.3) and `--games` K (20, 40), plays every run's best weights and the hand-set weights on
200 validation deals, and copies the best run's weights to `results/annealing/best_weights.json` (with the
selection record). `grid_summary.csv` compares all runs.

### Freeze settings before the final evaluation

```bash
python scripts/freeze.py --max-seconds-per-move 1.0
```

Picks the Monte Carlo budget with the highest mean margin in the dev budget sweep among budgets taking at most
`--max-seconds-per-move` in that sweep, and records it with the code and weights hashes in `results/FROZEN.json`.

### Check engine fairness

```bash
python scripts/check_fairness.py --players 3 4 5 6 7 --seeds 3000 --out results/engine/fairness_random.csv
```

### Benchmark speed

```bash
python scripts/benchmark.py --players 4 --agents greedy tuned mc:n_sims=100 --games 10
```

## Agents

An agent spec is `name` or `name:key=value,...`, for example `mc:n_sims=200,objective=win`.

| Name | Agent | Parameters |
|---|---|---|
| `random` | Random legal moves (7Wonder-RL-Lib's `RandomAI`) | none |
| `rulebased` | Rule-based player (7Wonder-RL-Lib's `RuleBasedAI`) | none |
| `greedy` | One-step look-ahead with hand-set feature weights (`HeuristicAgent`) | `weights` (JSON path) |
| `tuned` | `greedy` with simulated-annealing weights | `weights` (default `results/annealing/best_weights.json`) |
| `mc` | Flat Monte Carlo search with determinization (`MonteCarloAgent`) | `n_sims` (default `100`), `objective` (`margin` or `win`), `rollout` (`random`) |

The Monte Carlo agent is flat Monte Carlo, not MCTS: for each distinct legal option it averages the final score
margin of random playouts, each from a freshly sampled hidden state. MCTS, bandit allocation and other rollout
policies were planned as optional extensions and are not implemented.

### Hidden information

`env.determinize(seat, rng)` (`SevenWonEnv/envs/hiddenInfo.py`) samples everything the seat cannot see from what
it has observed: every hand it has held, every move's kind and every public card, Halicarnassus' builds from the
discard pile (and, for Halicarnassus itself, the piles it looked through). Each sample is a complete game record
that is checked before use: cards are conserved (7 per hand, exact deck contents and guild count, no extra
copies), hands passed the right way, each discarded card that Halicarnassus took back was discarded earlier, and
the seat's view of the sample equals its view of the real game. Invalid samples raise an error instead of being
used. Every recorded game is checked the same way (`env.check()`).

## Engine changes from 7Wonder-RL-Lib

The engine is a fork of [7Wonder-RL-Lib](https://github.com/MirrorCraze/7Wonder-RL-Lib) (MIT). Besides the turn
loop rewrite noted in `SevenWonderEnv.py`, results from December 7, 2026 on include:

* Hands pass left in Ages I and III and right in Age II (rulebook p. 5); upstream passed the other way.
* A neighbour's either/or resource card sells one unit per purchase (upstream counted it for several resources).
* Hidden-state sampling for Monte Carlo is constrained and checked as described above.

## Data

`players.csv`: one row per player per game: seed (deal), rotation, seat, agent, score and score breakdown, coins,
margin, rank, win share (ties share the win), wonder, side, stages, time per move.

`decisions.csv.gz`: one row per decision: age, turn and phase (`turn`, `end_of_turn` for Halicarnassus,
`end_of_age` for Babylon's last card), the decider's city, every opponent's public city (`opp1` = left neighbour,
then further left, so `opp{N-1}` is the right neighbour), the hand, everything the decider has observed this game
(`seen_hands`, `moves_seen`, `looks`, `pile_seen`), every legal option (`options`: `code:left:right`, code = card
code x 4 + action code) and the option taken, then the decider's final score, win and margin. Card codes index
`CARD_NAMES` in `SevenWonderEnv.py`; `wonders.simulate.multi_hot` turns code lists into 0/1 vectors.

## Layout

| Path | Contents |
|---|---|
| `SevenWondersEnv/SevenWonEnv/` | Game engine and card data (fork of 7Wonder-RL-Lib) |
| `SevenWondersEnv/SevenWonEnv/envs/hiddenInfo.py` | What a seat knows, hidden-state sampling, world checks |
| `wonders/agents/` | Agents and the agent registry |
| `wonders/features.py` | Board features and hand-set weights for the heuristic |
| `wonders/simulate.py` | Plays one seeded game and makes the data rows |
| `wonders/tournament.py` | Seed sets, tournament scheduling and parallel running |
| `wonders/metrics.py`, `wonders/stats.py` | Win rate, score, margin, time per move, paired differences, fairness tests |
| `wonders/provenance.py` | Source and weights hashes, versions, frozen-settings check |
| `scripts/` | Command-line scripts |
| `tests/` | Tests |
| `results/` | Output (see the stages above) |
