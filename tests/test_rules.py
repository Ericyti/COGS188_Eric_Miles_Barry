"""Rules checked against hand-worked examples (seat 1's left neighbour is seat 3, right neighbour is seat 2)."""
from collections import Counter

import pytest
from helpers import BUILD, BUILD_FREE, DISCARD, WONDER, card, first, give, scripted, setup_env

from SevenWonEnv.envs.SevenWonderEnv import SevenWonderEnv

THREE = [("Rhodes", "A"), ("Giza", "A"), ("Babylon", "A")]  # starting resources: ore, stone, clay


# ---------------------------------------------------------------- card data
def test_card_data_fixes():
    assert card("press").getResource == {"type": "papyrus", "amount": 1}
    caravansery = {r["type"] for r in card("caravansery").getResource["resource"]}
    assert caravansery == {"wood", "stone", "ore", "clay"}
    assert card("bazar").getResource["effect"] == "threeGreyTwoCoin"
    assert card("builders guild").getResource["effect"] == "allStagesOneVP"
    env = setup_env([("Alexandria", "A"), ("Giza", "A"), ("Babylon", "A")])
    stage2 = env.playerList[1].wonders.step[2].getResource
    assert {r["type"] for r in stage2["resource"]} == {"wood", "stone", "ore", "clay"}


def test_deck_sizes_and_guilds():
    for n in range(3, 8):
        env = SevenWonderEnv(player=n, seed=n)
        for age in (1, 2, 3):
            hands = env.cardShuffled[age - 1]
            assert len(hands) == n and all(len(hand) == 7 for hand in hands)
        guilds = [c for hand in env.cardShuffled[2] for c in hand if c.color == "purple"]
        assert len(guilds) == n + 2
        assert len({c.name for c in guilds}) == n + 2


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_hands_pass_left_right_left(n):
    """Rulebook p. 5: hands pass to the left neighbour in Ages I and III and to the right neighbour in Age II.
    The left neighbour is the one whose resources cost westTradePrices (seat i-1); the right one is seat i+1."""
    env = SevenWonderEnv(player=n, seed=n)
    assert env.playerList[1].left.player == n and env.playerList[1].right.player == 2
    passes = Counter()
    while not env.done:
        before = {s: Counter(c.name for c in env.playerList[s].hand) for s in env.seats()}
        age, last = env.age, env.turn == 5
        used = {}

        def chooser(game, seat, options, kind):
            if kind == "turn":
                used[seat] = options[0].card.name  # option 0 discards the first card in hand
            return 0

        env.play_turn(chooser)
        if last:
            continue
        for s in env.seats():
            p = env.playerList[s]
            to = p.left if age % 2 == 1 else p.right
            assert Counter(c.name for c in to.hand) == before[s] - Counter([used[s]])
            passes[age] += 1
    assert set(passes) == {1, 2, 3}


# ---------------------------------------------------------------- scoring
def test_science_with_wild_symbol():
    p = setup_env(THREE).playerList[1]
    p.resource["compass"] = 2
    assert p.scienceVP(0) == 4
    assert p.scienceVP(1) == 9  # the wild becomes a third compass (upstream could only make it a tablet: 5)
    p.resource.update(compass=1, wheel=1, tablet=1)
    assert p.scienceVP(0) == 10  # 1 + 1 + 1 + one set (7)
    assert p.scienceVP(1) == 13  # 4 + 1 + 1 + 7


def test_babylon_science_stage_counts_as_wild():
    env = setup_env([("Babylon", "A"), ("Giza", "A"), ("Rhodes", "A")])
    p = env.playerList[1]
    p.resource["compass"] = 2
    p.wonders.stage = 2  # stage 2 = any science symbol
    breakdown = p.scoreBreakdown()
    assert breakdown["science"] == 9
    assert breakdown["wonder"] == 3


def test_military_conflicts_and_strategists_guild():
    env = setup_env([("Giza", "A"), ("Ephesus", "A"), ("Babylon", "A")])
    p1, p2, p3 = (env.playerList[s] for s in (1, 2, 3))
    p1.resource["shield"], p2.resource["shield"], p3.resource["shield"] = 3, 1, 1
    for _ in range(6):
        env.play_turn(scripted({}))  # everybody discards
    assert env.age == 2
    assert (p1.warVP, p1.warLoseVP) == (2, 0)  # beats both neighbours in Age I (+1 each)
    assert (p2.warVP, p2.warLoseVP) == (0, 1)  # loses to p1, ties p3
    assert p2.scoreBreakdown()["military"] == -1
    give(p2, "strategists guild")  # 1 VP per neighbours' defeat token: p1 has 0, p3 has 1
    assert p2.scoreBreakdown()["guild"] == 1


def test_guilds_builders_magistrates_and_olympia_copy():
    env = setup_env([("Olympia", "B"), ("Giza", "A"), ("Babylon", "A")])
    p1, p2, p3 = (env.playerList[s] for s in (1, 2, 3))
    p1.wonders.stage, p2.wonders.stage, p3.wonders.stage = 1, 2, 0
    give(p1, "builders guild")  # own + neighbours' stages = 3
    give(p3, "altar", "theater")
    give(p2, "baths")
    give(p1, "magistrates guild")  # neighbours' blue cards = 3
    assert p1.scoreBreakdown()["guild"] == 6
    # Olympia B stage 3: copy a neighbour's guild. Spies guild from p1's seat counts p1's neighbours' red cards.
    give(p2, "spies guild", "stockade", "barracks")
    give(p3, "guard tower")
    p1.activateEffect("copyPurpleNeighbor")
    assert p1.scoreBreakdown()["guild"] == 6 + 3


def test_breakdown_matches_total_and_vp_counter():
    env = setup_env(THREE)
    p = env.playerList[1]
    give(p, "altar", "baths", "haven", "lumber yard", "clay pit")
    p.wonders.stage = 1
    p.VP += 3  # Rhodes A stage 1 is 3 VP (normally added when the stage is built)
    breakdown = p.scoreBreakdown()
    assert breakdown["civilian"] == 5 and breakdown["wonder"] == 3 and breakdown["commercial"] == 2
    assert sum(breakdown.values()) == p.endGameCal()
    assert p.VP == breakdown["civilian"] + breakdown["wonder"]


# ---------------------------------------------------------------- costs and trading
def test_trade_quantity_and_split_between_neighbours():
    env = setup_env(THREE)
    p1, p2, p3 = (env.playerList[s] for s in (1, 2, 3))
    p2.resource["ore"] = 1  # right neighbour
    p3.resource["ore"] = 1  # left neighbour
    assert p1.checkLeftRight(2, "ore") == (2, 2)
    p1.activateEffect("eastTradingRaws")  # right neighbour's raw materials now cost 1
    assert p1.checkLeftRight(2, "ore") == (2, 1)
    p2.resource["ore"] = 0
    assert p1.checkLeftRight(2, "ore") is None  # only one ore available in total
    assert p1.checkLeftRight(1, "ore") == (2, 0)


def test_either_or_card_sells_one_unit_per_purchase():
    """A neighbour's Clay Pit (clay OR ore) can supply clay or ore in one purchase, not both."""
    env = setup_env([("Giza", "A"), ("Ephesus", "A"), ("Alexandria", "A")])  # stone, papyrus, glass
    p1, p2, p3 = (env.playerList[s] for s in (1, 2, 3))
    p1.coin = 10
    give(p2, "clay pit", "lumber yard")  # right neighbour: clay-or-ore, wood
    stables = card("stables")  # wood + clay + ore
    assert p1.playable(stables) == (-1, -1)  # one clay pit cannot cover both clay and ore
    give(p3, "ore vein")  # left neighbour now sells the ore
    assert p1.playable(stables) == (2, 4)  # ore from the left; wood and clay from the right


def test_only_brown_grey_and_starting_resources_are_tradable():
    env = setup_env(THREE)
    p1, p2 = env.playerList[1], env.playerList[2]
    give(p2, "forum")  # yellow: produces a manufactured good for its owner only
    assert p2.tradableAmount("glass") == 0
    give(p2, "tree farm")  # brown wood/clay choice: buyable
    assert p2.tradableAmount("clay") == 1
    assert p2.tradableAmount("stone") == 1  # Giza's starting resource
    give(p1, "forum")
    assert p1.playable(card("workshop")) == (0, 0)  # own forum pays for the glass


def test_chain_builds_are_free():
    env = setup_env(THREE)
    p1 = env.playerList[1]
    assert p1.playable(card("forum")) == (-1, -1)  # needs 2 clay; only 1 clay (Babylon) next door
    give(p1, "baths")
    assert p1.playable(card("aqueduct")) == (0, 0) and p1.coinCost(card("aqueduct")) == 0
    give(p1, "west trading post")  # forum's prerequisite is either trading post
    assert p1.playable(card("forum")) == (0, 0)


def test_build_pays_neighbour_at_end_of_turn():
    env = setup_env(THREE, hands=[["baths", "altar", "theater", "loom", "press", "glassworks", "lumber yard"], None, None])
    p1, p2, p3 = (env.playerList[s] for s in (1, 2, 3))
    baths = [o for o in env.options(1) if o.card.name == "baths" and o.action == BUILD]
    assert len(baths) == 1 and (baths[0].left, baths[0].right) == (0, 2)  # stone bought from Giza (right)
    env.play_turn(scripted({1: ("baths", BUILD)}))
    assert p1.coin == 3 - 2
    assert p2.coin == 3 + 3 + 2  # discarded (+3) and was paid 2
    assert p3.coin == 3 + 3
    assert p1.scoreBreakdown()["civilian"] == 3


def test_coin_cost_is_paid_to_bank():
    env = setup_env(THREE, hands=[["clay pit", "altar"], None, None])
    env.play_turn(scripted({1: ("clay pit", BUILD)}))
    assert env.playerList[1].coin == 2


def test_cannot_build_a_structure_twice():
    env = setup_env(THREE, hands=[["altar", "theater"], None, None])
    give(env.playerList[1], "altar")
    actions = {(o.card.name, o.action) for o in env.options(1)}
    assert ("altar", BUILD) not in actions and ("altar", DISCARD) in actions
    assert ("theater", BUILD) in actions


# ---------------------------------------------------------------- wonders and special effects
def test_all_wonder_stages_can_be_built():
    env = setup_env([("Giza", "A"), ("Rhodes", "A"), ("Babylon", "A")])
    p1 = env.playerList[1]
    p1.resource.update(stone=4, wood=3)
    for _ in range(3):
        env.play_turn(scripted({1: first(WONDER)}))
    assert p1.wonders.stage == 3  # upstream's off-by-one made the last stage unbuildable
    assert not any(o.action == WONDER for o in env.options(1))
    assert p1.scoreBreakdown()["wonder"] == 3 + 5 + 7
    assert p1.card == []  # tucked cards are not structures...
    assert len(env.discarded) == 6  # ...and not discards (only seats 2 and 3 discarded)


def test_vineyard_counts_neighbour_cards_built_the_same_turn():
    env = setup_env(THREE, hands=[["vineyard", "altar"], ["lumber yard", "altar"], None])
    env.play_turn(scripted({1: ("vineyard", BUILD), 2: ("lumber yard", BUILD)}))
    assert env.playerList[1].coin == 3 + 1


def test_bazar_counts_grey_cards_in_three_cities():
    env = setup_env(THREE, hands=[["bazar", "altar"], None, None])
    give(env.playerList[1], "loom", "glassworks")
    give(env.playerList[2], "press")
    env.play_turn(scripted({1: ("bazar", BUILD)}))
    assert env.playerList[1].coin == 3 + 2 * 3


def test_babylon_b_plays_its_seventh_card():
    env = setup_env([("Babylon", "B"), ("Giza", "A"), ("Rhodes", "A")])
    p1 = env.playerList[1]
    p1.activateEffect("playSeventhCard")
    p1.resource.update(wood=5, clay=5, ore=5, stone=5, papyrus=5, glass=5, loom=5)
    p1.coin = 20
    log = []
    keep_last = lambda options, kind: first(BUILD)(options, kind) if kind == "seventh_card" else 0  # noqa: E731
    for _ in range(6):
        env.play_turn(scripted({1: keep_last}, log))
    assert log.count((1, "seventh_card")) == 1
    assert len(p1.card) == 1
    assert len(env.discarded) + len(p1.card) == 21


def test_halicarnassus_builds_from_discard_for_free():
    env = setup_env([("Halicarnassus", "A"), ("Giza", "A"), ("Rhodes", "A")])
    p1 = env.playerList[1]
    p1.resource.update(clay=2, ore=2)
    log = []
    pick = lambda options, kind: 0 if kind == "discard_build" else first(WONDER)(options, kind)  # noqa: E731
    env.play_turn(scripted({1: pick}, log))
    env.play_turn(scripted({1: pick}, log))  # stage 2: build a discarded card at the end of this turn
    assert log.count((1, "discard_build")) == 1
    assert len(p1.card) == 1
    assert all(c is not p1.card[0] for c in env.discarded)
    assert len(env.discarded) == 3
    assert p1.coin == 3  # free, even for cards with a coin cost


def test_olympia_a_free_build_once_per_age():
    env = setup_env([("Olympia", "A"), ("Giza", "A"), ("Rhodes", "A")])
    p1 = env.playerList[1]
    p1.activateEffect("freeStructure")
    env.play_turn(scripted({1: first(BUILD_FREE)}))
    assert len(p1.card) == 1
    for _ in range(5):
        assert not any(o.action == BUILD_FREE for o in env.options(1))
        env.play_turn(scripted({}))
    assert env.age == 2
    assert any(o.action == BUILD_FREE for o in env.options(1))
