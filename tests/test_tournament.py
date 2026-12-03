import pytest

from wonders.metrics import seat_win_rates, summarize
from wonders.tournament import TUNING_SEED_BASE, head_to_head, rotations, round_robin_matchups, run_jobs, schedule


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


def test_run_and_summarize_small_tournament():
    jobs = schedule(round_robin_matchups(["random", "greedy"], 3), n_seeds=3)
    players, decisions = run_jobs(jobs, processes=1, log_decisions=True, progress=False)
    assert len(players) == len(jobs) * 3 and players["game_id"].nunique() == len(jobs)
    assert decisions["game_id"].nunique() == len(jobs)
    summary = summarize(players)
    assert len(summary) == 4  # 2 matchups x 2 agents
    assert (summary["games"] == 9).all()
    assert summary["chance"].tolist() == pytest.approx([1 / 3] * 4)
    assert summary["win_rate"].between(0, 1).all()
    for matchup, rows in summary.groupby("matchup"):
        # focal agent's per-seat win rate + 2 x opponents' per-seat win rate = 1
        focal = matchup.split(" vs ")[0]
        focal_wr = rows.loc[rows["agent"] == focal, "win_rate"].item()
        other_wr = rows.loc[rows["agent"] != focal, "win_rate"].item()
        assert focal_wr + 2 * other_wr == pytest.approx(1.0)
    assert set(seat_win_rates(players)["seat"]) == {1, 2, 3}
