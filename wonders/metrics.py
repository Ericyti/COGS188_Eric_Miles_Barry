"""Evaluation metrics with 95% intervals that respect how the games were generated.

Units: within one game, several seats can hold the same agent (the N-1 opponents in a head-to-head table); their
rows are averaged first, so a win rate is a per-seat rate comparable to the 1/N chance level. The deal (seed) is
the unit of replication: every lineup is played on the same deals and each deal is replayed once per seat
rotation, so rotations of one deal are not independent. Intervals therefore cluster by deal:

* score, margin and time per move: t interval over deal means;
* win rate: Wilson interval with the deal-clustered effective sample size (stats.win_rate_interval), which stays
  inside [0, 1] and has non-zero width at 0% and 100%;
* paired differences between agents in the same games (``paired``): t interval over deal means of the per-game
  difference, so both agents face the same deals, seats and opponents. If every deal gives exactly the same
  win-rate difference (e.g. two agents that never win), the t interval would have zero width; the win-rate
  difference then falls back to the two agents' Wilson intervals added as if their errors were perfectly
  negatively correlated (conservative, and never zero width);
* seat fairness (``seat_win_rates``, ``fairness_tests``): games there are independent (one per seed), each seat
  gets a Wilson interval (also Bonferroni-adjusted for the N seats) and each player count an omnibus chi-square
  test of equal win shares.

Do not pool result folders that reuse seeds: their games are the same deals, not extra evidence.
"""
import itertools

import pandas as pd

from SevenWonEnv.envs.mainGameEnv.PlayerClass import SCORE_CATEGORIES
from wonders.stats import chi2_sf, cluster_ci, win_rate_interval, wilson

LEVEL = 0.95
OUTCOMES = ["win_share", "score", "margin", "seconds_per_move", *("vp_" + c for c in SCORE_CATEGORIES)]


def per_game(players, by=("matchup", "agent")):
    """One row per (group, game): agent-level outcomes averaged over its seats in that game."""
    by = [c for c in by if c in players.columns]
    keys = by + ["game_id", "seed"]
    return players.groupby(keys, sort=False)[OUTCOMES].mean().reset_index()


def summarize(players, by=("matchup", "agent")):
    """Per group: games, deals, chance, win rate [lo, hi], mean score/margin/time per move [lo, hi], VP."""
    games = per_game(players, by)
    by = [c for c in by if c in games.columns]
    rows = []
    for key, group in games.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        n_players = players.loc[players["game_id"].isin(group["game_id"]), "n_players"]
        rate, lo, hi, n_eff = win_rate_interval(group["win_share"], group["seed"], LEVEL)
        row.update({
            "games": len(group),
            "deals": group["seed"].nunique(),
            "chance": 1.0 / n_players.iloc[0] if n_players.nunique() == 1 else float("nan"),
            "win_rate": rate,
            "win_rate_lo": lo,
            "win_rate_hi": hi,
            "win_rate_n_eff": n_eff,
        })
        for column, name in (("score", "mean_score"), ("margin", "mean_margin"), ("seconds_per_move", "seconds_per_move")):
            mean, lo, hi = cluster_ci(group[column], group["seed"], LEVEL)
            row.update({name: mean, name + "_lo": lo, name + "_hi": hi})
        for category in SCORE_CATEGORIES:
            row["vp_" + category] = group["vp_" + category].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired(players, by=("matchup",)):
    """Differences between every two agents that sat at the same games (A minus B), clustered by deal."""
    games = per_game(players, tuple(by) + ("agent",))
    by = [c for c in by if c in games.columns]
    rows = []
    for key, group in games.groupby(by, sort=False) if by else [((), games)]:
        key = key if isinstance(key, tuple) else (key,)
        agents = list(dict.fromkeys(group["agent"]))
        wide = group.pivot_table(index=["game_id", "seed"], columns="agent", values=["win_share", "score", "margin"])
        for a, b in itertools.combinations(agents, 2):
            both = wide.dropna(subset=[("win_share", a), ("win_share", b)])
            if both.empty:
                continue
            seeds = both.index.get_level_values("seed")
            row = {**dict(zip(by, key)), "agent_a": a, "agent_b": b, "games": len(both), "deals": len(set(seeds))}
            for column in ("win_share", "score", "margin"):
                diff = both[(column, a)] - both[(column, b)]
                mean, lo, hi = cluster_ci(diff.to_numpy(), seeds, LEVEL)
                if column == "win_share" and not hi > lo:
                    pa, la, ua, _ = win_rate_interval(both[(column, a)], seeds, LEVEL)
                    pb, lb, ub, _ = win_rate_interval(both[(column, b)], seeds, LEVEL)
                    lo, hi = max(-1.0, mean - (pa - la) - (ub - pb)), min(1.0, mean + (ua - pa) + (pb - lb))
                name = {"win_share": "win_rate_diff", "score": "score_diff", "margin": "margin_diff"}[column]
                row.update({name: mean, name + "_lo": lo, name + "_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


def seat_win_rates(players):
    """Win rate by seat with Wilson intervals (plain and Bonferroni-adjusted for the N seats of a player count).

    Meant for fairness runs where every seat holds the same agent and every game is a different deal."""
    rows = []
    for (n_players, seat), group in players.groupby(["n_players", "seat"]):
        n = len(group)
        rate = group["win_share"].mean()
        lo, hi = wilson(rate, n, LEVEL)
        adj_lo, adj_hi = wilson(rate, n, 1 - (1 - LEVEL) / n_players)
        chance = 1.0 / n_players
        rows.append({
            "n_players": n_players, "seat": seat, "games": n, "win_rate": rate,
            "win_rate_lo": lo, "win_rate_hi": hi, "chance": chance,
            "inside_95ci": lo <= chance <= hi,
            "win_rate_lo_bonferroni": adj_lo, "win_rate_hi_bonferroni": adj_hi,
            "inside_bonferroni": adj_lo <= chance <= adj_hi,
        })
    return pd.DataFrame(rows)


def fairness_tests(players):
    """Per player count: chi-square test that every seat has the same expected win share (N-1 df)."""
    rows = []
    for n_players, group in players.groupby("n_players"):
        games = group["game_id"].nunique()
        wins = group.groupby("seat")["win_share"].sum().reindex(range(1, n_players + 1), fill_value=0.0)
        expected = games / n_players
        stat = float(((wins - expected) ** 2 / expected).sum())
        rows.append({"n_players": n_players, "games": games, "chi2": stat, "df": n_players - 1,
                     "p_value": chi2_sf(stat, n_players - 1)})
    return pd.DataFrame(rows)


def format_summary(summary):
    """Compact human-readable table."""
    out = summary.copy()
    out["win_rate"] = ["{:.3f} [{:.3f}, {:.3f}]".format(v, lo, hi)
                       for v, lo, hi in zip(summary["win_rate"], summary["win_rate_lo"], summary["win_rate_hi"])]
    out["mean_score"] = ["{:.1f} [{:.1f}, {:.1f}]".format(v, lo, hi) for v, lo, hi in
                         zip(summary["mean_score"], summary["mean_score_lo"], summary["mean_score_hi"])]
    out["mean_margin"] = ["{:+.1f} [{:+.1f}, {:+.1f}]".format(v, lo, hi) for v, lo, hi in
                          zip(summary["mean_margin"], summary["mean_margin_lo"], summary["mean_margin_hi"])]
    out["ms_per_move"] = (summary["seconds_per_move"] * 1000).round(2)
    keep = [c for c in ("matchup", "agent", "games", "deals", "chance", "win_rate", "mean_score", "mean_margin",
                        "ms_per_move") if c in out]
    return out[keep].to_string(index=False)


def format_paired(table):
    out = table.copy()
    for name in ("win_rate_diff", "margin_diff"):
        out[name] = ["{:+.3f} [{:+.3f}, {:+.3f}]".format(v, lo, hi)
                     for v, lo, hi in zip(table[name], table[name + "_lo"], table[name + "_hi"])]
    keep = [c for c in ("matchup", "agent_a", "agent_b", "games", "deals", "win_rate_diff", "margin_diff") if c in out]
    return out[keep].to_string(index=False)
