"""Helpers for building hand-made game positions in tests."""
from SevenWonEnv.envs.SevenWonderEnv import CARD_OBJECTS, WONDER_LIST, SevenWonderEnv
from SevenWonEnv.envs.mainGameEnv.PlayerClass import BUILD, BUILD_FREE, DISCARD, WONDER  # noqa: F401
from SevenWonEnv.envs.mainGameEnv.WonderClass import Wonder
from SevenWonEnv.envs.mainGameEnv.resourceClass import Resource


def card(name):
    """A Card object by name."""
    for by_count in CARD_OBJECTS.values():
        for by_color in by_count.values():
            for cards in by_color.values():
                for c in cards:
                    if c.name == name:
                        return c
    raise KeyError(name)


def set_wonder(player, name, side):
    """Give a fresh player a specific wonder board (resets its resources)."""
    for key in player.resource:
        player.resource[key] = 0
    data = WONDER_LIST[name]
    player.assignWonders(Wonder(name, side, Resource(data["initial"]["type"], data["initial"]["amount"]), **data[side]))


def setup_env(wonders, hands=None, seed=0):
    """Env whose seats have the given (wonder, side) boards and optionally the given hands (lists of names)."""
    env = SevenWonderEnv(player=len(wonders), seed=seed)
    for seat, (name, side) in enumerate(wonders, start=1):
        set_wonder(env.playerList[seat], name, side)
        if hands is not None and hands[seat - 1] is not None:
            env.playerList[seat].assignHand([card(n) for n in hands[seat - 1]])
    return env


def give(player, *names):
    """Put cards straight into a city (no cost) and apply their effects."""
    for name in names:
        c = card(name)
        player.card.append(c)
        player.color[c.color] += 1
        player.gain(c)


def scripted(picks, log=None):
    """Chooser: picks maps seat -> (card name, action) or a callable(options, kind) -> index; others discard.

    Option 0 is always "discard the first card in hand", so unspecified seats just discard.
    """

    def chooser(env, seat, options, kind):
        if log is not None:
            log.append((seat, kind))
        want = picks.get(seat)
        if want is None:
            return 0
        if callable(want):
            return want(options, kind)
        for i, option in enumerate(options):
            if option.card.name == want[0] and option.action == want[1]:
                return i
        raise AssertionError("{} is not legal for seat {}: {}".format(want, seat, options))

    return chooser


def first(action):
    """Chooser callback: the first option with this action, else discard."""

    def pick(options, kind):
        for i, option in enumerate(options):
            if option.action == action:
                return i
        return 0

    return pick
