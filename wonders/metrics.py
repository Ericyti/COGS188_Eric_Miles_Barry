"""Evaluation metrics with 95% confidence intervals, treating games (not turns or seats) as the unit.

When several seats in one game hold the same agent (e.g. the N-1 opponents in a head-to-head table), their rows
are averaged within the game first, so the win rate is a per-seat rate comparable to the 1/N chance level.
"""
import numpy as np
import pandas as pd

from SevenWonEnv.envs.mainGameEnv.PlayerClass import SCORE_CATEGORIES

Z95 = 1.959964


def _ci(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan")
    return Z95 * values.std(ddof=1) / np.sqrt(len(values))


def per_game(players, by=("matchup", "agent")):
    """One row per (group, game): agent-level outcomes averaged over its seats in that game."""
    by = [c for c in by if c in players.columns]
    columns = ["win_share", "score", "margin", "seconds_per_move", *("vp_" + c for c in SCORE_CATEGORIES)]
    return players.groupby(by + ["game_id"], sort=False)[columns].mean().reset_index()


def summarize(players, by=("matchup", "agent")):
    """Win rate, mean score, score margin and time per move (each with a 95% CI) per group."""
    games = per_game(players, by)
    by = [c for c in by if c in games.columns]
    rows = []
    for key, group in games.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        n_players = players.loc[players["game_id"].isin(group["game_id"]), "n_players"]
        row.update(
            {
                "games": len(group),
                "chance": 1.0 / n_players.iloc[0] if n_players.nunique() == 1 else float("nan"),
                "win_rate": group["win_share"].mean(),
                "win_rate_ci": _ci(group["win_share"]),
                "mean_score": group["score"].mean(),
                "mean_score_ci": _ci(group["score"]),
                "mean_margin": group["margin"].mean(),
                "mean_margin_ci": _ci(group["margin"]),
                "seconds_per_move": group["seconds_per_move"].mean(),
            }
        )
        for category in SCORE_CATEGORIES:
            row["vp_" + category] = group["vp_" + category].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def seat_win_rates(players):
    """Win rate by seat (for checking that seats are fair when every player is the same agent)."""
    rows = []
    for (n_players, seat), group in players.groupby(["n_players", "seat"]):
        rows.append(
            {
                "n_players": n_players,
                "seat": seat,
                "games": len(group),
                "win_rate": group["win_share"].mean(),
                "win_rate_ci": _ci(group["win_share"]),
                "chance": 1.0 / n_players,
            }
        )
    return pd.DataFrame(rows)


def format_summary(summary):
    """Compact human-readable table."""
    out = summary.copy()
    out["win_rate"] = [
        "{:.3f} ± {:.3f}".format(v, c) for v, c in zip(summary["win_rate"], summary["win_rate_ci"])
    ]
    out["mean_score"] = ["{:.1f} ± {:.1f}".format(v, c) for v, c in zip(summary["mean_score"], summary["mean_score_ci"])]
    out["mean_margin"] = [
        "{:+.1f} ± {:.1f}".format(v, c) for v, c in zip(summary["mean_margin"], summary["mean_margin_ci"])
    ]
    out["ms_per_move"] = (summary["seconds_per_move"] * 1000).round(2)
    keep = [c for c in ("matchup", "agent", "games", "chance", "win_rate", "mean_score", "mean_margin", "ms_per_move") if c in out]
    return out[keep].to_string(index=False)
