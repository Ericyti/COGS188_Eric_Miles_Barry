"""Whole-game mechanics: full games, invariants, seeding, the gym-style API and search support."""
import random
from collections import Counter

import pytest
from helpers import BUILD, BUILD_FREE, DISCARD, WONDER, card

from SevenWonEnv.envs import hiddenInfo
from SevenWonEnv.envs.hiddenInfo import InconsistentWorld, seatView
from SevenWonEnv.envs.SevenWonderEnv import CARD_OBJECTS, WONDER_NAMES, SevenWonderEnv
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


def play_until(n, seed, age, turn):
    env = SevenWonderEnv(player=n, seed=seed)
    env.setPersonality([RandomAI] * n)
    while (env.age, env.turn) < (age, turn):
        env.play_turn()
    return env


def scrub_hidden(env, seat):
    """Replace everything `seat` cannot see with junk (hand sizes and the kind of every move are public)."""
    junk = card("palace")
    for s in env.seats():
        if s != seat:
            env.playerList[s].assignHand([junk] * len(env.playerList[s].hand))
    for rec in env.history.values():
        for record in rec["turns"] + ([rec["end"]] if rec["end"] else []):
            for s in record["hands"]:
                if s != seat:
                    record["hands"][s] = None
            for s, (action, c) in record["events"].items():
                if s != seat and action not in (BUILD, BUILD_FREE):
                    record["events"][s] = (action, junk)
    for entry in env.discardBuilds:  # only Halicarnassus saw the pile it looked through
        if entry["seat"] != seat:
            entry["pile"] = [junk.name] * len(entry["pile"])
    env.discarded = [junk] * len(env.discarded)
    env.cardShuffled = [[[junk] * 7 for _ in env.seats()] for _ in range(3)]


def sample_names(env, seat, rng_seed):
    sim = env.determinize(seat, random.Random(rng_seed))
    hands = {s: sorted(c.name for c in sim.playerList[s].hand) for s in sim.seats()}
    future = [[sorted(c.name for c in hand) for hand in deck] for deck in sim.cardShuffled[sim.age:]]
    return hands, sorted(c.name for c in sim.discarded), future


@pytest.mark.parametrize("n,age,turn", [(3, 1, 4), (4, 2, 3), (5, 3, 0), (3, 3, 5), (7, 2, 5)])
def test_determinize_uses_only_what_the_seat_saw(n, age, turn):
    """Two games that look identical to seat 1 must give identical samples: opponents' hands, face-down
    discards, hidden moves and future decks are replaced with junk in one copy and nothing may change."""
    for seed in range(6):
        real = play_until(n, seed, age, turn)
        scrubbed = play_until(n, seed, age, turn)
        scrub_hidden(scrubbed, 1)
        for rng_seed in (0, 1):
            assert sample_names(real, 1, rng_seed) == sample_names(scrubbed, 1, rng_seed)


def test_determinize_unseen_guild_does_not_matter():
    """Swapping an opponent's unseen guild for a guild that is not in the game changes nothing seat 1 can see."""
    guilds = CARD_OBJECTS[3][3]["purple"]
    swapped = 0
    for seed in range(20):
        env = play_until(3, seed, 3, 0)
        in_game = {c.name for s in env.seats() for c in env.playerList[s].hand}
        mine = {c.name for c in env.playerList[1].hand}
        spare = next((g for g in guilds if g.name not in in_game), None)
        target = next(((s, i) for s in (2, 3) for i, c in enumerate(env.playerList[s].hand)
                       if c.color == "purple" and c.name not in mine), None)
        if spare is None or target is None:
            continue
        before = sample_names(env, 1, 3)
        env.playerList[target[0]].hand[target[1]] = spare
        assert sample_names(env, 1, 3) == before
        swapped += 1
    assert swapped >= 5


def test_determinize_is_consistent_with_what_the_seat_saw():
    for seed in range(10):
        env = play_until(4, seed, 2, 3)  # Age II passes right: seat 1 passed its hands to seat 2
        sim = env.determinize(1, random.Random(seed))
        assert sim.check() == [] and seatView(sim, 1) == seatView(env, 1)
        assert [c.name for c in sim.playerList[1].hand] == [c.name for c in env.playerList[1].hand]
        for s in env.seats():
            assert sim.public_board(s) == env.public_board(s)
            assert len(sim.playerList[s].hand) == len(env.playerList[s].hand)
        # The hand seat 1 held last turn is now with seat 2, minus seat 1's card and seat 2's (unknown) card.
        last = env.history[2]["turns"][-1]
        assert last["packets"][1] == env.packet[2]
        seen_hand = [c.name for c in last["hands"][1]]
        seen_hand.remove(last["events"][1][1].name)
        sampled = [c.name for c in sim.playerList[2].hand]
        assert all(sampled.count(name) <= seen_hand.count(name) for name in sampled)
        # No card is dealt more often than the Age II deck has it.
        deck = Counter(c.name for c in env._deckCards(2)[0])
        dealt = Counter(c.name for s in sim.seats() for c in sim.playerList[s].hand)
        for record in env.history[2]["turns"]:
            dealt.update(c.name for action, c in record["events"].values() if action in (BUILD, BUILD_FREE))
        assert all(dealt[name] <= deck[name] for name in dealt)
        assert sim.cardShuffled[2] != env.cardShuffled[2]  # Age III deck re-drawn


# ---------------------------------------------------------------- hidden-state samples are possible worlds
def special_game(n, seed, halicarnassus_side, policy_seed):
    """A game with Halicarnassus, Babylon B and (4+ players) Olympia A, played by wonder-hungry random players."""
    from helpers import set_wonder

    env = SevenWonderEnv(player=n, seed=seed)

    def force(seat, name, side):
        other = next((s for s in env.seats() if env.playerList[s].wonders.name == name and s != seat), None)
        old = env.playerList[seat].wonders
        set_wonder(env.playerList[seat], name, side)
        if other is not None:
            set_wonder(env.playerList[other], old.name, old.side)

    force(1 + seed % n, "Halicarnassus", halicarnassus_side)
    force(1 + (seed + 1) % n, "Babylon", "B")
    if n > 3:
        force(1 + (seed + 2) % n, "Olympia", "A")
    rng = random.Random(policy_seed)

    def policy(game, seat, options, kind):
        stages = [i for i, o in enumerate(options) if o.action == WONDER]
        return rng.choice(stages) if stages and rng.random() < 0.6 else rng.randrange(len(options))

    return env, policy


def physical_problems(env, sim, seat):
    """The audit's independent checks: sizes, discard count, card total, deck multiplicities, own hand."""
    problems = []
    if any(len(sim.playerList[s].hand) != len(env.playerList[s].hand) for s in env.seats()):
        problems.append("hand size")
    if len(sim.discarded) != len(env.discarded):
        problems.append("discard count")
    total = sum(len(p.hand) + len(p.card) + p.wonders.stage for p in sim.playerList.values()) + len(sim.discarded)
    if total != 7 * env.player * env.age:
        problems.append("card total")
    deck = Counter(c.name for age in range(1, env.age + 1) for c in sum(env._deckCards(age), []))
    held = Counter(c.name for p in sim.playerList.values() for c in p.hand + p.card)
    held.update(c.name for c in sim.discarded)
    if held - deck:
        problems.append("more copies than the decks have")
    if [c.name for c in sim.playerList[seat].hand] != [c.name for c in env.playerList[seat].hand]:
        problems.append("own hand changed")
    return problems


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_real_games_pass_the_world_checks(n):
    for seed in range(8):
        env = SevenWonderEnv(player=n, seed=seed)
        env.setPersonality([RandomAI] * n)
        while not env.done:
            assert env.check() == []
            env.play_turn()
        assert env.check() == []


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_samples_are_possible_worlds_with_wonder_specials(n):
    """Every seat, every turn and inside Babylon/Halicarnassus decisions, with Halicarnassus taking cards back
    from the discard pile (the audit's failure: duplicated or extra cards after such a recovery)."""
    recoveries = 0
    for seed in range(n, n + 12):
        env, policy = special_game(n, seed, "AB"[seed % 2], seed)

        def chooser(game, seat, options, kind):
            if kind != "turn":
                for s in game.seats():
                    sim = game.determinize(s, random.Random(seed))
                    assert sim.check() == [] and physical_problems(game, sim, s) == []
            return policy(game, seat, options, kind)

        while True:
            assert env.check() == []
            for s in env.seats():
                sim = env.determinize(s, random.Random(s))
                assert physical_problems(env, sim, s) == []
                assert seatView(sim, s) == seatView(env, s)
            if env.done:
                break
            env.play_turn(chooser)
        recoveries += sum(e["card"] is not None for e in env.discardBuilds)
    assert recoveries >= 3


def test_halicarnassus_finding_nothing_to_build_is_respected():
    """A look through a non-empty pile that found nothing buildable means every card in it was one Halicarnassus
    had already built: samples must keep that true (checkWorld) for every seat."""
    from helpers import set_wonder

    empty_looks = 0
    for k in range(60):
        n = 4 + k % 4
        env = SevenWonderEnv(player=n, seed=50_000 + k)
        hal = 1 + k % n
        other = next((s for s in env.seats() if env.playerList[s].wonders.name == "Halicarnassus" and s != hal), None)
        old = env.playerList[hal].wonders
        set_wonder(env.playerList[hal], "Halicarnassus", "AB"[k % 2])
        if other is not None:
            set_wonder(env.playerList[other], old.name, old.side)
        H, rng = env.playerList[hal], random.Random(k)

        def chooser(game, seat, options, kind):
            built = {c.name for c in H.card}
            if kind != "turn":
                return rng.randrange(len(options))
            if seat == hal:
                stage = [i for i, o in enumerate(options) if o.action == WONDER]
                if stage and {c.name for c in game.discarded} <= built:
                    return stage[0]
                builds = [i for i, o in enumerate(options) if o.action == BUILD]
                return rng.choice(builds) if builds else 0
            bait = [i for i, o in enumerate(options) if o.action == DISCARD and o.card.name in built]
            if bait and rng.random() < 0.5:
                return rng.choice(bait)
            keep = [i for i, o in enumerate(options) if o.action != DISCARD]
            return rng.choice(keep) if keep else 0

        while not env.done:
            env.play_turn(chooser)
            if any(e["card"] is None and e["pile"] for e in env.discardBuilds):
                for s in env.seats():
                    sim = env.determinize(s, random.Random(s))
                    assert sim.check() == [] and physical_problems(env, sim, s) == []
        empty_looks += sum(e["card"] is None and bool(e["pile"]) for e in env.discardBuilds)
    assert empty_looks >= 3


def test_check_finds_reversed_passing_and_impossible_samples(monkeypatch):
    env = play_until(4, 3, 1, 3)
    assert env.check() == []
    assert env.history[1]["turns"][1]["packets"] == {1: 2, 2: 3, 3: 4, 4: 1}  # Age I: seat 2 passed to seat 1
    bad = env.clone()
    bad.history[1]["turns"][1] = dict(bad.history[1]["turns"][1], packets={1: 4, 2: 1, 3: 2, 4: 3})
    assert any("wrong way" in problem for problem in bad.check())

    real = hiddenInfo.sampleWorld

    def duplicating(kn, rng):  # a world with one hidden card replaced by a copy of another card
        world = real(kn, rng)
        hands = world["hands"][kn.age]
        victim = next(p for p in sorted(hands) if hands[p] and env.packet[kn.seat] != p)
        hands[victim][0] = world["moves"][1][1][0]
        return world

    monkeypatch.setattr(hiddenInfo, "sampleWorld", duplicating)
    with pytest.raises(InconsistentWorld):
        env.determinize(1, random.Random(0))
