"""State features phi(s) for the heuristic agents: V_w(s) = w . phi(s).

Features that only pay off later in the game (production, coins, discounts, chains, science symbols) are scaled
by the fraction of the game still to play, so one weight vector works across all three Ages.
"""
import numpy as np

from SevenWonEnv.envs.SevenWonderEnv import CARD_LIST

RAW = ("wood", "clay", "ore", "stone")
MANUFACTURED = ("papyrus", "glass", "loom")
SCIENCE = ("compass", "wheel", "tablet")
TOTAL_TURNS = 18

FEATURE_NAMES = (
    "points",  # VP if the game ended now (all categories, including conflicts already fought)
    "raw_production",  # raw-material units produced (each "choose one" source counts once), x remaining
    "manufactured_production",  # manufactured-good units produced, x remaining
    "coins",  # coins in hand, x remaining (their end-game value is already in `points`)
    "military_outlook",  # VP from conflicts not yet fought if shields stayed as they are now
    "wonder_stages",  # wonder stages built
    "science_symbols",  # science symbols owned (wild ones included), x remaining
    "trade_discounts",  # resource prices reduced to 1 coin (trading posts, marketplace, Olympia B), x remaining
    "chain_prerequisites",  # built structures that make a later card free, x remaining
)

DEFAULT_WEIGHTS = {
    "points": 1.0,
    "raw_production": 1.0,
    "manufactured_production": 1.2,
    "coins": 0.3,
    "military_outlook": 0.5,
    "wonder_stages": 0.5,
    "science_symbols": 0.8,
    "trade_discounts": 0.3,
    "chain_prerequisites": 0.8,
}


def _chainPrerequisites():
    names = set()
    for byCount in CARD_LIST.values():
        for byColor in byCount.values():
            for cards in byColor.values():
                for card in cards:
                    pay = card["payResource"]
                    if pay["type"] == "choose":
                        prereq = pay["resource"][0]["name"]
                        names.update(prereq if isinstance(prereq, list) else [prereq])
    return frozenset(names)


CHAIN_PREREQUISITES = _chainPrerequisites()


def weights_vector(weights):
    """dict / sequence -> np.array in FEATURE_NAMES order (missing dict keys default to 0)."""
    if isinstance(weights, dict):
        unknown = set(weights) - set(FEATURE_NAMES)
        if unknown:
            raise KeyError("unknown feature(s): {}".format(sorted(unknown)))
        return np.array([float(weights.get(name, 0.0)) for name in FEATURE_NAMES])
    vector = np.asarray(weights, dtype=float)
    if vector.shape != (len(FEATURE_NAMES),):
        raise ValueError("expected {} weights, got shape {}".format(len(FEATURE_NAMES), vector.shape))
    return vector


def _production(player, kinds):
    fixed = sum(player.resource[k] for k in kinds)
    choices = sum(
        1
        for source in player.choosecard + player.chooseStage
        if any(option["type"] in kinds for option in source.getResource["resource"])
    )
    return fixed + choices


def _militaryOutlook(player, age_index):
    """VP from the conflicts still to come (Ages age_index..3) if nobody's shields changed."""
    total = 0
    for neighbour in (player.left, player.right):
        mine, theirs = player.resource["shield"], neighbour.resource["shield"]
        for age in range(age_index, 4):
            if mine > theirs:
                total += 2 * age - 1
            elif mine < theirs:
                total -= 1
    return total


def features(env, seat):
    """phi(s) for `seat` as an array in FEATURE_NAMES order."""
    p = env.playerList[seat]
    turns_done = (env.age - 1) * 6 + env.turn
    remaining = max(TOTAL_TURNS - turns_done, 0) / TOTAL_TURNS
    # Conflicts of the current Age have not been fought yet unless the game is over.
    next_conflict_age = 4 if env.done else env.age
    discounts = sum(price == 1 for price in p.eastTradePrices.values()) + sum(
        price == 1 for price in p.westTradePrices.values()
    )
    return np.array(
        [
            p.endGameCal(),
            _production(p, RAW) * remaining,
            _production(p, MANUFACTURED) * remaining,
            p.coin * remaining,
            _militaryOutlook(p, next_conflict_age),
            p.wonders.stage,
            (sum(p.resource[k] for k in SCIENCE) + p.wildScienceCount()) * remaining,
            discounts * remaining,
            sum(card.name in CHAIN_PREREQUISITES for card in p.card) * remaining,
        ],
        dtype=float,
    )
