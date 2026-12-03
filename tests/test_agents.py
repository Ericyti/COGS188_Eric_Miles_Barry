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
