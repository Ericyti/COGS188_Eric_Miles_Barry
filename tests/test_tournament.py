import json

import numpy as np
import pandas as pd
import pytest

from wonders.metrics import fairness_tests, paired, seat_win_rates, summarize
from wonders.provenance import check_frozen, provenance, sha256_file, source_hash
from wonders.simulate import play_game
from wonders.stats import chi2_sf, cluster_ci, t_ppf, win_rate_interval, wilson
from wonders.tournament import (
    SEED_SET_SIZE,
    SEED_SETS,
    TUNING_SEED_BASE,
    head_to_head,
    rotations,
    round_robin_matchups,
    run_jobs,
    schedule,
    seed_set_of,
)


def test_schedule_rotates_every_lineup_through_every_seat_on_shared_deals():
    assert rotations(["a", "b", "c"]) == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert head_to_head("mc", "random", 4) == ["mc", "random", "random", "random"]
    matchups = round_robin_matchups(["x", "y"], 3)
    assert set(matchups) == {"x vs y", "y vs x"}
    jobs = schedule(matchups, n_seeds=2, seed_base=TUNING_SEED_BASE)
    assert len(jobs) == 2 * 2 * 3
    assert {job["seed"] for job in jobs} == {TUNING_SEED_BASE, TUNING_SEED_BASE + 1}
    focal_seats = {(job["seed"], job["agents"].index("x")) for job in jobs if job["extra"]["matchup"] == "x vs y"}
    assert focal_seats == {(s, i) for s in (TUNING_SEED_BASE, TUNING_SEED_BASE + 1) for i in range(3)}


def test_seed_sets_are_disjoint_and_bounded():
    bases = sorted(SEED_SETS.values())
    assert all(b - a >= SEED_SET_SIZE for a, b in zip(bases, bases[1:]))
    assert min(bases) >= SEED_SET_SIZE  # the superseded results used seeds 0+
    assert seed_set_of(SEED_SETS["eval"] + 5) == "eval" and seed_set_of(3) is None
    with pytest.raises(ValueError):
        schedule({"m": ["random", "random", "random"]}, SEED_SET_SIZE + 1, SEED_SETS["dev"])


def test_run_and_summarize_small_tournament():
    jobs = schedule(round_robin_matchups(["random", "greedy"], 3), n_seeds=3)
    players, decisions = run_jobs(jobs, processes=1, log_decisions=True, progress=False)
    assert len(players) == len(jobs) * 3 and players["game_id"].nunique() == len(jobs)
    assert decisions["game_id"].nunique() == len(jobs)
    summary = summarize(players)
    assert len(summary) == 4  # 2 matchups x 2 agents
    assert (summary["games"] == 9).all() and (summary["deals"] == 3).all()
    assert summary["chance"].tolist() == pytest.approx([1 / 3] * 4)
    assert summary["win_rate"].between(0, 1).all()
    assert ((summary["win_rate_lo"] <= summary["win_rate"]) & (summary["win_rate"] <= summary["win_rate_hi"])).all()
    assert (summary["win_rate_hi"] > summary["win_rate_lo"]).all()
    for matchup, rows in summary.groupby("matchup"):
        # focal agent's per-seat win rate + 2 x opponents' per-seat win rate = 1
        focal = matchup.split(" vs ")[0]
        focal_wr = rows.loc[rows["agent"] == focal, "win_rate"].item()
        other_wr = rows.loc[rows["agent"] != focal, "win_rate"].item()
        assert focal_wr + 2 * other_wr == pytest.approx(1.0)
    pairs = paired(players)
    assert len(pairs) == 2 and (pairs["deals"] == 3).all()
    assert set(seat_win_rates(players)["seat"]) == {1, 2, 3}


def test_stats_helpers():
    assert t_ppf(0.975, 19) == pytest.approx(2.093024, abs=1e-5)
    assert chi2_sf(3.841459, 1) == pytest.approx(0.05, abs=1e-6)
    assert chi2_sf(11.070498, 5) == pytest.approx(0.05, abs=1e-6)
    lo, hi = wilson(0.0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-4)


def test_win_rate_interval_is_never_zero_width_and_clusters_by_deal():
    deals = np.repeat(np.arange(20), 4)  # 20 deals x 4 seat rotations
    rate, lo, hi, n_eff = win_rate_interval(np.zeros(80), deals)
    assert rate == 0 and lo == 0 and hi > 0.1 and n_eff == 20  # no wins: falls back to the number of deals
    # perfectly correlated rotations (a deal is won in all 4 rotations or none) carry only 20 deals of evidence
    shares = np.repeat(np.array([1, 0] * 10, dtype=float), 4)
    rate, lo, hi, n_eff = win_rate_interval(shares, deals)
    assert rate == 0.5 and n_eff == pytest.approx(20, rel=0.1)
    _, plain_lo, plain_hi = (None, *wilson(0.5, 80))
    assert hi - lo > plain_hi - plain_lo
    mean, lo, hi = cluster_ci(np.repeat(np.arange(10.0), 3), np.repeat(np.arange(10), 3))
    assert mean == 4.5 and lo < 4.5 < hi


def test_paired_differences_use_the_same_games():
    rows = []
    for seed in range(6):
        for r in range(2):
            gid = "m|{}|{}".format(seed, r)
            a_wins = (seed + r) % 3 == 0
            for seat, agent in enumerate(["a", "b"], 1):
                win = float(a_wins if agent == "a" else not a_wins)
                rows.append({"matchup": "m", "game_id": gid, "seed": seed, "rotation": r, "n_players": 2,
                             "seat": seat, "agent": agent, "win_share": win, "score": 10 * win, "margin": 5 * win,
                             "seconds_per_move": 0.0, **{"vp_" + c: 0 for c in
                             ("military", "treasury", "wonder", "civilian", "commercial", "guild", "science")}})
    table = paired(pd.DataFrame(rows))
    row = table.iloc[0]
    assert (row["agent_a"], row["agent_b"], row["games"], row["deals"]) == ("a", "b", 12, 6)
    assert row["win_rate_diff"] == pytest.approx(2 * 4 / 12 - 1)
    assert row["win_rate_diff_lo"] < row["win_rate_diff"] < row["win_rate_diff_hi"]


def test_fairness_chi_square():
    rows = [{"n_players": 3, "seat": s, "game_id": g, "win_share": float(s == 1 + g % 3)}
            for g in range(300) for s in (1, 2, 3)]
    assert fairness_tests(pd.DataFrame(rows))["p_value"].item() == pytest.approx(1.0)
    rows = [{"n_players": 3, "seat": s, "game_id": g, "win_share": float(s == 1)} for g in range(300) for s in (1, 2, 3)]
    assert fairness_tests(pd.DataFrame(rows))["p_value"].item() < 1e-6


def test_decision_records_hold_the_full_observation():
    players, decisions = play_game(["random", "greedy", "random", "random", "random"], seed=SEED_SETS["dev"] + 3,
                                   log_decisions=True)
    d = pd.DataFrame(decisions)
    turns = d[d["kind"] == "turn"]
    assert set(d["phase"]) <= {"turn", "end_of_turn", "end_of_age"}
    assert d.loc[d["kind"] == "discard_build", "turn"].between(1, 6).all()
    assert sorted(turns.groupby(["seat", "age"])["turn"].apply(list).iloc[0]) == [1, 2, 3, 4, 5, 6]
    row = d.iloc[40]
    assert row["opp1_seat"] == (row["seat"] - 2) % 5 + 1 and row["opp4_seat"] == row["seat"] % 5 + 1
    assert row["opp1_built"] == row["left_built"] and row["opp4_built"] == row["right_built"]
    assert row["opp5_seat"] is None
    assert len(row["options"].split()) == row["n_options"]
    assert row["options"].split()[row["option_index"]].startswith(str(row["action_card"] * 4))
    assert row["moves_seen"].count("=") == 5 * ((row["age"] - 1) * 7 + row["turn"] - 1)


def test_final_evaluation_refuses_changed_settings(tmp_path):
    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"weights": {"points": 1.0}}))
    frozen = {"mc_spec": "mc:n_sims=100", "tuned_weights_sha256": sha256_file(weights), "source_sha256": source_hash()}
    path = tmp_path / "FROZEN.json"
    path.write_text(json.dumps(frozen))
    spec = "tuned:weights={}".format(weights.as_posix())
    assert check_frozen(path, ["random", spec, "mc:n_sims=100"])["mc_spec"] == "mc:n_sims=100"
    with pytest.raises(SystemExit):
        check_frozen(path, ["random", "mc:n_sims=200"])
    assert check_frozen(path, ["mc:n_sims=200"], allow_other_mc=True)
    weights.write_text(json.dumps({"weights": {"points": 2.0}}))
    with pytest.raises(SystemExit):
        check_frozen(path, [spec])
    record = provenance([spec])
    assert record["source_sha256"] == source_hash() and record["weights"][spec]["sha256"] == sha256_file(weights)


def test_paired_win_rate_difference_is_not_zero_width_when_nobody_varies():
    rows = []
    for seed in range(10):
        gid = "m|{}|0".format(seed)
        for seat, agent in enumerate(["a", "b", "c"], 1):
            win = float(agent == "c")
            rows.append({"matchup": "m", "game_id": gid, "seed": seed, "rotation": 0, "n_players": 3, "seat": seat,
                         "agent": agent, "win_share": win, "score": seat + seed, "margin": seat - seed,
                         "seconds_per_move": 0.0, **{"vp_" + c: 0 for c in
                         ("military", "treasury", "wonder", "civilian", "commercial", "guild", "science")}})
    table = paired(pd.DataFrame(rows)).set_index(["agent_a", "agent_b"])
    a_b = table.loc[("a", "b")]
    assert a_b["win_rate_diff"] == 0 and a_b["win_rate_diff_lo"] < 0 < a_b["win_rate_diff_hi"]
