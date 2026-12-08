from SevenWonEnv.envs.mainGameEnv.Personality import Personality


class Agent(Personality):
    """Base class for our agents.

    The env calls ``choose(env, seat, options, kind)`` and expects an index into ``options``.
    ``kind`` is "turn" for the 18 normal decisions, "seventh_card" (Babylon B) or "discard_build" (Halicarnassus).
    ``self.rng`` is reseeded by the env from the game seed, so use it for all randomness.

    Agents may only use what ``seat`` can observe: ``options``, ``env.observation(seat)`` /
    ``env.public_board(...)``, the seat's own Player object, and ``env.determinize(seat, rng)`` /
    ``env.preview(...)`` for look-ahead. Never read other players' hands, ``env.cardShuffled``, the contents of
    ``env.discarded``, other seats' entries in ``env.history`` or Halicarnassus' ``pile`` in ``env.discardBuilds``.
    """

    name = "agent"

    def choose(self, env, seat, options, kind):
        raise NotImplementedError

    def make_choice(self, player, age, options):
        raise NotImplementedError("{} must be run inside SevenWonderEnv, which calls choose()".format(type(self).__name__))

    def __repr__(self):
        return "{}()".format(type(self).__name__)
