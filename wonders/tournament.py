"""Schedules and runs many games.

Fairness: every lineup is played on the same deals (seeds), and each lineup is rotated through every seat, so
each agent plays every board/deal from every seat. Tuning and evaluation use disjoint seed ranges.
"""
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from wonders.simulate import play_game

EVAL_SEED_BASE = 0  # evaluation games use seeds EVAL_SEED_BASE + k
TUNING_SEED_BASE = 1_000_000  # simulated annealing / parameter tuning uses seeds TUNING_SEED_BASE + k

ID_COLUMNS = ["matchup", "game_id", "seed", "rotation", "n_players", "seat", "agent"]


def rotations(lineup):
    """All cyclic seat rotations of a lineup (agent i sits in every seat once)."""
    lineup = list(lineup)
    return [lineup[i:] + lineup[:i] for i in range(len(lineup))]


def head_to_head(focal, opponent, n_players):
    """One copy of `focal` against n_players - 1 copies of `opponent`."""
    return [focal] + [opponent] * (n_players - 1)


def round_robin_matchups(agents, n_players):
    """Every ordered pair (A vs B and B vs A) as head-to-head tables: {name: lineup}."""
    return {
        "{} vs {}".format(a, b): head_to_head(a, b, n_players) for a in agents for b in agents if a != b
    }


def schedule(matchups, n_seeds, seed_base=EVAL_SEED_BASE):
    """Jobs for every matchup x seed x seat rotation."""
    jobs = []
    for name, lineup in matchups.items():
        for k in range(n_seeds):
            seed = seed_base + k
            for r, seated in enumerate(rotations(lineup)):
                jobs.append(
                    {
                        "agents": seated,
                        "seed": seed,
                        "game_id": "{}|{}|{}".format(name, seed, r),
                        "extra": {"matchup": name, "rotation": r},
                    }
                )
    return jobs


def _run_job(job, log_decisions=False, sides="random"):
    return play_game(
        job["agents"],
        job["seed"],
        game_id=job["game_id"],
        sides=sides,
        log_decisions=log_decisions,
        extra=job["extra"],
    )


def _run_job_star(args):
    return _run_job(*args)


def _ordered(df):
    first = [c for c in ID_COLUMNS if c in df.columns]
    return df[first + [c for c in df.columns if c not in first]]


def run_jobs(jobs, processes=1, log_decisions=False, sides="random", progress=True, pool=None):
    """Run jobs (in parallel when processes > 1 or an existing multiprocessing `pool` is given).

    Returns (players_df, decisions_df or None).
    """
    players, decisions = [], []
    start = time.perf_counter()
    args = [(job, log_decisions, sides) for job in jobs]
    if pool is not None:
        chunksize = max(1, len(jobs) // (pool._processes * 8))
        results = _collect(pool.imap_unordered(_run_job_star, args, chunksize=chunksize), len(jobs), start, progress)
    elif processes and processes > 1:
        with Pool(processes) as own_pool:
            return run_jobs(jobs, log_decisions=log_decisions, sides=sides, progress=progress, pool=own_pool)
    else:
        results = _collect(map(_run_job_star, args), len(jobs), start, progress)
    for game_players, game_decisions in results:
        players.extend(game_players)
        decisions.extend(game_decisions)
    players_df = _ordered(pd.DataFrame(players)).sort_values(["matchup", "seed", "rotation", "seat"], ignore_index=True)
    decisions_df = _ordered(pd.DataFrame(decisions)) if log_decisions else None
    return players_df, decisions_df


def _collect(iterator, total, start, progress):
    out = []
    step = max(1, total // 20)
    for i, result in enumerate(iterator, start=1):
        out.append(result)
        if progress and (i % step == 0 or i == total):
            elapsed = time.perf_counter() - start
            print("  {}/{} games  {:.0f}s elapsed, ~{:.0f}s left".format(i, total, elapsed, elapsed / i * (total - i)), flush=True)
    return out


def save(out_dir, players, decisions=None, summary=None, config=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    players.to_csv(out_dir / "players.csv", index=False)
    if decisions is not None:
        decisions.to_csv(out_dir / "decisions.csv.gz", index=False, compression="gzip")
    if summary is not None:
        summary.to_csv(out_dir / "summary.csv", index=False)
    if config is not None:
        with open(out_dir / "config.json", "wt", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
    return out_dir


def default_processes():
    return max(1, (os.cpu_count() or 2) - 1)
