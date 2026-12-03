"""Whole-game mechanics: full games, invariants, seeding, the gym-style API and search support."""
import random

import pytest

from SevenWonEnv.envs.SevenWonderEnv import WONDER_NAMES, SevenWonderEnv
from SevenWonEnv.envs.mainGameEnv.Personality import RandomAI
from SevenWonEnv.envs.mainGameEnv.PlayerClass import SCORE_CATEGORIES


def random_game(n, seed):
    env = SevenWonderEnv(player=n, seed=seed)
    env.setPersonality([RandomAI] * n)
    env.play_game()
    return env


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_random_games_satisfy_invariants(n):
    for seed in range(40):
        env = random_game(n, seed)
        assert env.done and env.age == 3
        players = env.playerList.values()
        # every card ends up built, tucked under a wonder stage, or discarded
        assert sum(len(p.card) + p.wonders.stage for p in players) + len(env.discarded) == 21 * n
        for p in players:
            breakdown = p.scoreBreakdown()
            assert sum(breakdown.values()) == p.endGameCal()
            assert p.VP == breakdown["civilian"] + breakdown["wonder"]
            assert p.coin >= 0
            assert len({c.name for c in p.card}) == len(p.card)  # no duplicate structures
        results = env.results()
        assert sum(r["win_share"] for r in results.values()) == pytest.approx(1.0)
        for r in results.values():
            assert r["score"] == sum(r["vp_" + c] for c in SCORE_CATEGORIES)
            assert r["wonder"] in WONDER_NAMES


def test_same_seed_same_game_and_different_seeds_differ():
    assert random_game(4, 123).results() == random_game(4, 123).results()
    assert len({str(random_game(3, s).results()) for s in range(5)}) > 1


def test_step_api():
    env = SevenWonderEnv(player=3, seed=1)
    env.setPersonality([RandomAI, RandomAI, RandomAI])
    for step in range(1, 19):
        out = env.step(None)
        assert len(out) == 3 and all(len(state) == 70 for state, _, _, _ in out)
        done = [d for _, _, d, _ in out]
        assert all(done) == (step == 18) and any(done) == (step == 18)
    results = env.results()
    assert [r for _, r, _, _ in out] == [results[s]["margin"] for s in (1, 2, 3)]
    with pytest.raises(RuntimeError):
        env.step(None)
    assert len(env.reset(seed=2)) == 70 and not env.done


def test_legal_action_codes_decode_to_cards_in_hand():
    env = SevenWonderEnv(player=3, seed=5)
    hand = {c.name for c in env.playerList[1].hand}
    codes = env.legalAction(1)
    assert codes and all(0 <= code < 300 for code in codes)
    assert {SevenWonderEnv.codeToAction(code)[0] for code in codes} <= hand


def test_missing_or_too_many_personalities():
    env = SevenWonderEnv(player=3, seed=0)
    env.setPersonality([RandomAI, RandomAI])
    with pytest.raises(RuntimeError):
        env.step(None)
    with pytest.raises(ValueError):
        env.setPersonality([RandomAI, RandomAI])


def test_clone_is_independent():
    env = SevenWonderEnv(player=3, seed=9)
    env.setPersonality([RandomAI] * 3)
    for _ in range(4):
        env.play_turn()
    snapshot = (env.age, env.turn, env.scores(), {s: [c.name for c in p.hand] for s, p in env.playerList.items()},
                {s: p.coin for s, p in env.playerList.items()}, len(env.discarded))
    sim = env.clone()
    rng = random.Random(0)
    sim.play_game(lambda game, seat, options, kind: rng.randrange(len(options)))
    assert sim.done and not env.done
    assert snapshot == (env.age, env.turn, env.scores(), {s: [c.name for c in p.hand] for s, p in env.playerList.items()},
                        {s: p.coin for s, p in env.playerList.items()}, len(env.discarded))


def test_determinize_resamples_only_hidden_information():
    env = SevenWonderEnv(player=4, seed=11)
    env.setPersonality([RandomAI] * 4)
    for _ in range(8):  # into Age II
        env.play_turn()
    sim = env.determinize(1, random.Random(0))
    assert [c.name for c in sim.playerList[1].hand] == [c.name for c in env.playerList[1].hand]
    for s in env.seats():
        assert sim.public_board(s) == env.public_board(s)
        assert len(sim.playerList[s].hand) == len(env.playerList[s].hand)
    hidden = lambda game: sorted(c.name for s in (2, 3, 4) for c in game.playerList[s].hand)  # noqa: E731
    assert hidden(sim) == hidden(env)
    assert any(
        [c.name for c in sim.playerList[s].hand] != [c.name for c in env.playerList[s].hand] for s in (2, 3, 4)
    )
    assert all(len(hand) == 7 for hand in sim.cardShuffled[2])
    assert sim.cardShuffled[2] != env.cardShuffled[2]  # Age III deck re-drawn
