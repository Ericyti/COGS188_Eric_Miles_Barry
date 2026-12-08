import json

import pytest
from helpers import BUILD, card, setup_env

from wonders.agents import AGENTS, HeuristicAgent, MonteCarloAgent, make_agent, parse_spec
from wonders.features import DEFAULT_WEIGHTS, FEATURE_NAMES, features
from wonders.simulate import multi_hot, play_game


def test_parse_spec():
    assert parse_spec("mc:n_sims=200,objective=win") == ("mc", {"n_sims": 200, "objective": "win"})
    assert parse_spec("tuned:weights=results/x.json") == ("tuned", {"weights": "results/x.json"})
    with pytest.raises(ValueError):
        parse_spec("alphazero")


@pytest.mark.parametrize("spec", ["random", "rulebased", "greedy", "mc:n_sims=5"])
def test_every_agent_finishes_a_game(spec):
    players, decisions = play_game([spec, "random", "greedy"], seed=3, log_decisions=True)
    assert [p["agent"] for p in players] == [spec, "random", "greedy"]
    assert all(p["decisions"] >= 18 for p in players)
    assert {d["seat"] for d in decisions} == {1, 2, 3}
    assert multi_hot([d["hand"] for d in decisions]).sum(axis=1).max() == 7


def test_games_with_search_agents_are_reproducible():
    lineup = ["mc:n_sims=5", "greedy", "random"]
    assert play_game(lineup, seed=4)[0][0]["score"] == play_game(lineup, seed=4)[0][0]["score"]


def test_tuned_agent_loads_weights(tmp_path):
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"weights": {**DEFAULT_WEIGHTS, "coins": 0.9}}))
    agent = make_agent("tuned:weights={}".format(path))
    assert agent.weights["coins"] == pytest.approx(0.9)
    assert "tuned" in AGENTS


def endgame_position():
    """Last turn of the game: seat 1 holds palace (8 VP, all resources owned) and altar (2 VP)."""
    env = setup_env([("Giza", "A"), ("Rhodes", "A"), ("Babylon", "A")],
                    hands=[["palace", "altar"], ["theater", "baths"], ["pawnshop", "stockade"]])
    env.age, env.turn = 3, 5
    env.playerList[1].resource.update(wood=1, clay=1, ore=1, stone=1, papyrus=1, glass=1, loom=1)
    return env


def test_features_shape():
    env = endgame_position()
    assert features(env, 1).shape == (len(FEATURE_NAMES),)


def test_heuristic_takes_the_obvious_points():
    env = endgame_position()
    options = env.options(1)
    choice = options[HeuristicAgent(seed=0).choose(env, 1, options, "turn")]
    assert (choice.card.name, choice.action) == ("palace", BUILD)


def test_monte_carlo_takes_the_obvious_points():
    env = endgame_position()
    options = env.options(1)
    choice = options[MonteCarloAgent(n_sims=40, seed=0).choose(env, 1, options, "turn")]
    assert (choice.card.name, choice.action) == ("palace", BUILD)


def test_monte_carlo_does_not_peek_at_hidden_cards():
    """Swapping opponents' hands or changing future decks must not change the decision."""
    env = setup_env([("Giza", "A"), ("Rhodes", "A"), ("Babylon", "A")], seed=21)
    options = env.options(1)
    before = MonteCarloAgent(n_sims=30, seed=5).choose(env, 1, options, "turn")
    p2, p3 = env.playerList[2], env.playerList[3]
    p2.hand, p3.hand = p3.hand, p2.hand
    env.cardShuffled[1] = env.cardShuffled[1][::-1]
    env.cardShuffled[2] = [[card("palace")] * 7] * 3
    assert MonteCarloAgent(n_sims=30, seed=5).choose(env, 1, env.options(1), "turn") == before


def test_monte_carlo_ignores_unseen_guilds():
    """Reported bug: changing a guild that seat 1 has never seen used to change the Monte Carlo move."""
    from SevenWonEnv.envs.SevenWonderEnv import CARD_OBJECTS, SevenWonderEnv
    from SevenWonEnv.envs.mainGameEnv.Personality import RandomAI

    guilds = CARD_OBJECTS[3][3]["purple"]
    checked = 0
    for seed in range(12):
        env = SevenWonderEnv(player=3, seed=seed)
        env.setPersonality([RandomAI] * 3)
        while env.age < 3:
            env.play_turn()
        in_game = {c.name for s in env.seats() for c in env.playerList[s].hand}
        mine = {c.name for c in env.playerList[1].hand}
        spare = next((g for g in guilds if g.name not in in_game), None)
        target = next(((s, i) for s in (2, 3) for i, c in enumerate(env.playerList[s].hand)
                       if c.color == "purple" and c.name not in mine), None)
        if spare is None or target is None:
            continue
        options = env.options(1)
        before = MonteCarloAgent(n_sims=30, seed=1).choose(env, 1, options, "turn")
        env.playerList[target[0]].hand[target[1]] = spare
        assert env.options(1) == options
        assert MonteCarloAgent(n_sims=30, seed=1).choose(env, 1, env.options(1), "turn") == before
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize("spec", ["greedy", "mc:n_sims=8"])
def test_agents_ignore_hidden_information(spec):
    """End to end: replacing everything seat 1 cannot see (opponents' hands, face-down discards, hidden moves,
    future decks) with junk must not change the agent's move. Covers every path, rollouts included."""
    from test_env import play_until, scrub_hidden

    for n, seed, age, turn in [(3, 0, 1, 2), (4, 1, 2, 4), (5, 2, 3, 1), (3, 3, 3, 5), (7, 4, 2, 2)]:
        real, fake = play_until(n, seed, age, turn), play_until(n, seed, age, turn)
        scrub_hidden(fake, 1)
        a, b = make_agent(spec), make_agent(spec)
        a.reseed("leak-test")
        b.reseed("leak-test")
        assert a.choose(real, 1, real.options(1), "turn") == b.choose(fake, 1, fake.options(1), "turn")
