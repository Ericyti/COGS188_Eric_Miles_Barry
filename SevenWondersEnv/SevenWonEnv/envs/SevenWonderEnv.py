# Based on 7Wonder-RL-Lib (https://github.com/MirrorCraze/7Wonder-RL-Lib), used under the MIT License:
#
# MIT License
#
# Copyright (c) 2023 Phudis Dawieang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Gymnasium environment for 7 Wonders (base game, 3-7 players).

Forked from MirrorCraze/7Wonder-RL-Lib (commit 2cc0e86, MIT). The upstream turn loop could not finish a
game; it is rewritten here around one rule: every turn, all players choose from the
same start-of-turn state, then the choices are resolved together.

One turn (``play_turn``) = every player picks an option -> cards are placed -> effects/coins are applied ->
neighbours receive trade payments -> (Babylon B 7th card, end of Age discards) -> Halicarnassus builds from
the discard pile -> hands pass, or at the end of an Age military conflicts are resolved and new hands dealt.
A game is exactly 18 turns.

Options are ``Option(card, left, right, action, stage)`` tuples (indexable like upstream's lists):
action -1 = discard for 3 coins, 0 = build paying ``left``/``right`` coins to neighbours (+ any coin cost),
1 = build for free (Olympia A), 2 = build the next wonder stage by tucking ``card``.
"""
import copy
import json
import os
import random
from time import perf_counter
from typing import NamedTuple, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from SevenWonEnv.envs.mainGameEnv.mainHelper import filterPlayer, buildCard, rotateHand, battle
from SevenWonEnv.envs.mainGameEnv.PlayerClass import Player, DISCARD, BUILD, BUILD_FREE, WONDER
from SevenWonEnv.envs.mainGameEnv.WonderClass import Wonder
from SevenWonEnv.envs.mainGameEnv.resourceClass import Resource
from SevenWonEnv.envs.mainGameEnv.cardClass import Card
from SevenWonEnv.envs.mainGameEnv.stageClass import Stage
from SevenWonEnv.envs.mainGameEnv.Personality import (  # noqa: F401  (re-exported for convenience)
    Personality,
    RandomAI,
    RuleBasedAI,
    Human,
    DQNAI,
)

_CARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mainGameEnv", "Card")


def _loadJson(name):
    with open(os.path.join(_CARD_DIR, name), "rt", encoding="utf-8") as fileOper:
        return json.load(fileOper)


CARD_LIST = _loadJson("card_list.json")
WONDER_LIST = _loadJson("wonders_list.json")["wonders"]
WONDER_NAMES = list(WONDER_LIST.keys())

# Card objects are immutable, so they are built once and shared by every game.
# CARD_OBJECTS[age][playerCount][color] -> list of Card
CARD_OBJECTS = {
    int(ageKey[-1]): {
        int(countKey[0]): {
            color: [buildCard(c["name"], color, c["payResource"], c["getResource"]) for c in cards]
            for color, cards in byColor.items()
        }
        for countKey, byColor in byCount.items()
    }
    for ageKey, byCount in CARD_LIST.items()
}

# Upstream card codes: 75 distinct card names in first-seen order (used by the 300 action codes).
CARD_NAMES = []
for _age in CARD_LIST:
    for _count in CARD_LIST[_age]:
        for _color in CARD_LIST[_age][_count]:
            for _card in CARD_LIST[_age][_count][_color]:
                if _card["name"] not in CARD_NAMES:
                    CARD_NAMES.append(_card["name"])
CARD_CODES = {name: code for code, name in enumerate(CARD_NAMES)}
N_CARDS = len(CARD_NAMES)

# option action -> upstream action code (cardCode * 4 + actionCode)
_ACTION_TO_CODE = {BUILD: 0, BUILD_FREE: 1, DISCARD: 2, WONDER: 3}
_CODE_TO_ACTION = {v: k for k, v in _ACTION_TO_CODE.items()}
ACTION_NAMES = {DISCARD: "discard", BUILD: "build", BUILD_FREE: "build_free", WONDER: "wonder"}
DECISION_KINDS = ("turn", "seventh_card", "discard_build")
TURNS_PER_AGE = 6


class Option(NamedTuple):
    card: Card
    left: int  # coins paid to the left neighbour
    right: int  # coins paid to the right neighbour
    action: int  # DISCARD / BUILD / BUILD_FREE / WONDER
    stage: Optional[Stage] = None  # the wonder stage being built (action == WONDER)

    @property
    def action_name(self):
        return ACTION_NAMES[self.action]

    @property
    def code(self):
        """Upstream action code: cardCode * 4 + actionCode."""
        return CARD_CODES[self.card.name] * 4 + _ACTION_TO_CODE[self.action]


class SevenWonderEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, player=3, seed=None, sides="random"):
        """
        Args:
            player: number of players (3-7).
            seed: seed for the deal, wonder boards and the personalities' random choices.
            sides: "random" (each board side drawn at random), "A" or "B".
        """
        super().__init__()
        if not 3 <= player <= 7:
            raise ValueError("7 Wonders supports 3 to 7 players, got {}".format(player))
        if sides not in ("random", "A", "B"):
            raise ValueError("sides must be 'random', 'A' or 'B'")
        self.player = player
        self.sides = sides
        self.personalityList = []
        self.decision_hook = None  # optional callable(env, seat, options, index, kind, seconds)
        # 75 unique cards * 4 actions (pay, play free, discard, wonder) = 300 actions; action = 4*cardCode + actionCode
        self.action_space = spaces.Discrete(4 * N_CARDS)
        # resourceAmountOwn(11) + colorAmountOwn(7) + ownEastTradingCost(7) + ownWestTradingCost(7) + coin(1)
        # + resourceAmountLeft(11) + colorAmountLeft(7) + resourceAmountRight(11) + colorAmountRight(7) + Age(1) = 70
        obserSpaceSize = (
            ([5] * 10 + [20] + [10] * 7 + [2] * 7 + [2] * 7 + [100])
            + ([5] * 10 + [20] + [10] * 7)
            + ([5] * 10 + [20] + [10] * 7)
            + [3]
        )
        self.observation_space = spaces.MultiDiscrete(obserSpaceSize)
        self._newGame(seed)

    # ------------------------------------------------------------------ setup
    def _ageDeck(self, age, rng):
        """The shuffled deck for `age`, dealt into `player` hands of 7 (Age III gets player+2 random guilds)."""
        cards, guilds = [], []
        for count in range(3, self.player + 1):
            for color, cardList in CARD_OBJECTS[age][count].items():
                (guilds if color == "purple" else cards).extend(cardList)
        if age == 3:
            cards.extend(rng.sample(guilds, self.player + 2))
        rng.shuffle(cards)
        assert len(cards) == 7 * self.player
        return [cards[i * 7 : (i + 1) * 7] for i in range(self.player)]

    def _newGame(self, seed):
        self.game_seed = seed
        self.rng = random.Random(seed)
        self.age = 1
        self.turn = 0  # turns completed in the current age (0-6)
        self.done = False
        self.discarded = []
        names = self.rng.sample(WONDER_NAMES, self.player)
        self.playerList = {}
        for seat in range(1, self.player + 1):
            newPlayer = Player(seat, self.player, None)
            side = self.sides if self.sides != "random" else self.rng.choice("AB")
            wonderData = WONDER_LIST[names[seat - 1]]
            initialResource = Resource(wonderData["initial"]["type"], wonderData["initial"]["amount"])
            newPlayer.assignWonders(Wonder(names[seat - 1], side, initialResource, **wonderData[side]))
            self.playerList[seat] = newPlayer
        for seat in range(1, self.player + 1):
            current = self.playerList[seat]
            current.assignLeftRight(self.playerList[current.left], self.playerList[current.right])
        self.cardShuffled = [self._ageDeck(age, self.rng) for age in (1, 2, 3)]
        for seat in range(1, self.player + 1):
            self.playerList[seat].assignHand(list(self.cardShuffled[0][seat - 1]))
        for seat, persona in enumerate(self.personalityList, start=1):
            self._assign(seat, persona)

    def _assign(self, seat, persona):
        if hasattr(persona, "reseed"):
            # Derive each player's random stream from the game seed so whole games are reproducible.
            persona.reseed("{}:{}".format(self.game_seed, seat) if self.game_seed is not None else self.rng.random())
        self.playerList[seat].assignPersonality(persona)

    def setPersonality(self, personalityList):
        """Assign personalities (classes or instances) to the next unassigned seats, in seat order."""
        if len(self.personalityList) + len(personalityList) > self.player:
            raise ValueError("Program Stopped : Add too many players' personality")
        for persona in personalityList:
            if isinstance(persona, type):
                persona = persona()
            self.personalityList.append(persona)
            self._assign(len(self.personalityList), persona)

    @property
    def unAssignedPersonality(self):
        return self.player - len(self.personalityList)

    def reset(self, seed=None, options=None):
        """Start a new game with the same personalities. Returns player 1's 70-dim state (upstream behaviour)."""
        self._newGame(seed)
        return self.state_vector(1)

    # ------------------------------------------------------------------ queries
    def seats(self):
        return range(1, self.player + 1)

    def options(self, seat):
        """Legal options for `seat` on a normal turn."""
        return [Option(*opt) if len(opt) == 5 else Option(*opt, None) for opt in self.playerList[seat].getOptions()]

    def legalAction(self, playerNum):
        """Legal upstream action codes (cardCode * 4 + actionCode) for a player."""
        return [option.code for option in self.options(playerNum)]

    @staticmethod
    def codeToAction(code):
        """Upstream action code -> (card name, option action)."""
        return CARD_NAMES[code // 4], _CODE_TO_ACTION[code % 4]

    def scores(self):
        return {seat: self.playerList[seat].endGameCal() for seat in self.seats()}

    def results(self):
        """Per-seat outcome. Ties on points are broken by coins; players still tied share the win."""
        scores = self.scores()
        keys = {seat: (scores[seat], self.playerList[seat].coin) for seat in self.seats()}
        best = max(keys.values())
        winners = [seat for seat in self.seats() if keys[seat] == best]
        out = {}
        for seat in self.seats():
            p = self.playerList[seat]
            out[seat] = {
                "score": scores[seat],
                **{"vp_" + category: vp for category, vp in p.scoreBreakdown().items()},
                "coins": p.coin,
                "margin": scores[seat] - max(scores[o] for o in self.seats() if o != seat),
                "rank": 1 + sum(keys[o] > keys[seat] for o in self.seats()),
                "won": seat in winners,
                "win_share": 1.0 / len(winners) if seat in winners else 0.0,
                "wonder": p.wonders.name,
                "side": p.wonders.side,
                "stages": p.wonders.stage,
                "shields": p.resource["shield"],
                "n_cards": len(p.card),
            }
        return out

    def public_board(self, seat):
        """Everything about a city that every player can see."""
        p = self.playerList[seat]
        return {
            "seat": seat,
            "wonder": p.wonders.name,
            "side": p.wonders.side,
            "stage": p.wonders.stage,
            "coins": p.coin,
            "shields": p.resource["shield"],
            "military": p.warVP - p.warLoseVP,
            "defeats": p.warLoseVP,
            "built": [card.name for card in p.card],
            "resources": dict(p.resource),
            "colors": dict(p.color),
        }

    def observation(self, seat):
        """What `seat` can observe: its own hand plus every city's public board."""
        p = self.playerList[seat]
        return {
            "age": self.age,
            "turn": self.turn + 1,
            "seat": seat,
            "n_players": self.player,
            "hand": [card.name for card in p.hand],
            "me": self.public_board(seat),
            "left": self.public_board(p.left.player),
            "right": self.public_board(p.right.player),
            "boards": {s: self.public_board(s) for s in self.seats()},
            "n_discarded": len(self.discarded),
        }

    def state_vector(self, playerNum):
        """Upstream's 70-dim numeric state for a player."""
        p = self.playerList[playerNum]
        state = list(p.resource.values()) + list(p.color.values())
        state += [price - 1 for price in p.eastTradePrices.values()]
        state += [price - 1 for price in p.westTradePrices.values()]
        state.append(p.coin)
        for neighbour in (p.left, p.right):
            state += list(neighbour.resource.values()) + list(neighbour.color.values())
        state.append(self.age - 1)
        return np.array(state).reshape((70,))

    # ------------------------------------------------------------------ playing
    def _ask(self, env, seat, options, kind):
        persona = self.playerList[seat].personality
        if persona is None:
            raise RuntimeError("Program Stopped : Some Players do not have personality.")
        if hasattr(persona, "choose"):  # agents that want the env, e.g. search agents
            return persona.choose(self, seat, options, kind)
        return persona.make_choice(self.playerList[seat], self.age, options)

    def _choose(self, chooser, seat, options, kind):
        start = perf_counter()
        index = chooser(self, seat, options, kind)
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(options):
            raise ValueError("player {} chose invalid option {!r} of {}".format(seat, index, len(options)))
        if self.decision_hook is not None:
            self.decision_hook(self, seat, options, int(index), kind, perf_counter() - start)
        return options[index]

    def _resolve(self, picks, pay=True):
        """Resolve {seat: Option} simultaneously: pay and place everything, then apply effects, then pay neighbours.

        Placing all cards before applying effects means e.g. Vineyard/Bazar count cards neighbours built this turn.
        """
        placed = {}
        owed = {seat: 0 for seat in self.seats()}
        for seat, option in picks.items():
            p = self.playerList[seat]
            if pay and option.action in (BUILD, WONDER):
                target = option.stage if option.action == WONDER else option.card
                p.coin -= p.coinCost(target) + option.left + option.right
                if p.coin < 0:
                    raise RuntimeError("player {} cannot afford {}".format(seat, option))
                owed[p.left.player] += option.left
                owed[p.right.player] += option.right
            placed[seat] = p.placeOption(option)
            if option.action == DISCARD:
                self.discarded.append(option.card)
        for seat, option in picks.items():
            self.playerList[seat].gainFromOption(option, placed[seat])
        for seat, coins in owed.items():
            self.playerList[seat].coin += coins

    def _seventhCards(self, chooser):
        """End of an Age: Babylon B (once built) plays its last card; everyone else's last card is discarded."""
        for seat in self.seats():
            p = self.playerList[seat]
            if "playSeventhCard" in p.endAgeEffect and p.hand:
                pick = self._choose(chooser, seat, self.options(seat), "seventh_card")
                self._resolve({seat: pick})
        for seat in self.seats():
            p = self.playerList[seat]
            self.discarded.extend(p.hand)
            p.assignHand([])

    def _discardBuilds(self, chooser):
        """Halicarnassus: at the end of the turn a stage with this effect was built, build a discarded card free."""
        for seat in self.seats():
            p = self.playerList[seat]
            if p.endTurnEffect != "buildDiscarded":
                continue
            p.endTurnEffect = None
            seen, options = set(), []
            for card in self.discarded:
                if card.name not in seen and not p.cardExist(card.name):
                    seen.add(card.name)
                    options.append(Option(card, 0, 0, BUILD))
            if not options:
                continue
            pick = self._choose(chooser, seat, options, "discard_build")
            self.discarded.remove(pick.card)
            p.hand.append(pick.card)
            self._resolve({seat: pick}, pay=False)

    def _endAge(self):
        for seat in self.seats():  # each pair of neighbours fights once
            battle(self.playerList[seat], self.playerList[seat].right, self.age)
        if self.age == 3:
            self.done = True
            return
        self.age += 1
        self.turn = 0
        for seat in self.seats():
            p = self.playerList[seat]
            p.assignHand(list(self.cardShuffled[self.age - 1][seat - 1]))
            if "freeStructure" in p.endAgeEffect:
                p.freeStructure = True

    def play_turn(self, chooser=None):
        """Play one simultaneous turn.

        Args:
            chooser: optional callable(env, seat, options, kind) -> option index. Defaults to asking each seat's
                personality. kind is "turn", "seventh_card" (Babylon B) or "discard_build" (Halicarnassus).
        """
        if self.done:
            raise RuntimeError("the game is over; call reset()")
        chooser = chooser or self._ask
        options = {seat: self.options(seat) for seat in self.seats()}
        picks = {seat: self._choose(chooser, seat, options[seat], "turn") for seat in self.seats()}
        self._resolve(picks)
        self.turn += 1
        lastTurn = self.turn == TURNS_PER_AGE
        if lastTurn:
            self._seventhCards(chooser)
        self._discardBuilds(chooser)
        if lastTurn:
            self._endAge()
        else:
            rotateHand(self.playerList, self.age)

    def play_game(self, chooser=None):
        """Play turns until the game ends; returns results()."""
        while not self.done:
            self.play_turn(chooser)
        return self.results()

    def step(self, action=None):
        """Proceed one turn of the game (all choices come from the personalities; `action` is ignored).

        Returns:
            List[tuple] of (new_state, reward, done, info), one per player. The reward is 0 until the game
            ends, then the player's score margin (own score minus best opponent score).
        """
        self.play_turn()
        results = self.results() if self.done else None
        out = []
        for seat in self.seats():
            info = {"age": self.age, "turn": self.turn}
            reward = 0
            if self.done:
                info.update(results[seat])
                reward = results[seat]["margin"]
            out.append((self.state_vector(seat), reward, self.done, info))
        return out

    # ------------------------------------------------------------------ search support
    def clone(self):
        """Independent copy of the game state (cards, stages and personalities are shared, not copied)."""
        memo = {id(self.action_space): self.action_space, id(self.observation_space): self.observation_space}
        for persona in self.personalityList:
            memo[id(persona)] = persona
        hook, self.decision_hook = self.decision_hook, None
        try:
            return copy.deepcopy(self, memo)
        finally:
            self.decision_hook = hook

    def determinize(self, seat, rng=None):
        """Copy of the game where everything `seat` cannot see is re-sampled.

        Opponents' current hands are pooled and re-dealt (same sizes), and decks for future Ages are rebuilt
        and reshuffled (including which guilds appear). `seat`'s own hand and all public boards are kept.
        """
        rng = rng or random.Random()
        sim = self.clone()
        others = [s for s in sim.seats() if s != seat]
        pool = [card for s in others for card in sim.playerList[s].hand]
        pool.sort(key=lambda card: (card.name, card.color))  # result depends only on WHICH cards are hidden
        rng.shuffle(pool)
        start = 0
        for s in others:
            size = len(sim.playerList[s].hand)
            sim.playerList[s].assignHand(pool[start : start + size])
            start += size
        for age in range(sim.age + 1, 4):
            sim.cardShuffled[age - 1] = sim._ageDeck(age, rng)
        sim.rng = random.Random(rng.random())
        return sim

    def preview(self, seat, option, kind="turn"):
        """Copy of the game with only `seat`'s option resolved (other players' simultaneous moves are unknown).

        Used for one-step look-ahead. The turn does not advance and hands do not pass.
        """
        sim = self.clone()
        if kind == "discard_build":  # the card comes from the discard pile and is built for free
            sim.discarded.remove(option.card)
            sim.playerList[seat].hand.append(option.card)
        sim._resolve({seat: option}, pay=(kind != "discard_build"))
        return sim

    # ------------------------------------------------------------------ misc / upstream helpers
    def getCardAge(self, age, player, cardList, rng=random):
        jsonAge = filterPlayer(cardList[age], player, rng)
        cardAge = []
        for color in jsonAge:
            for card in jsonAge[color]:
                cardAge.append(buildCard(card["name"], color, card["payResource"], card["getResource"]))
        return cardAge

    def printPersonality(self):
        for seat in self.seats():
            print(self.playerList[seat].personality)

    def render(self, mode="human"):
        lines = ["Game over" if self.done else "Age {} turn {}".format(self.age, self.turn + 1)]
        for seat in self.seats():
            p = self.playerList[seat]
            lines.append(
                "  P{} {} {} stage {}/{} | coins {:2d} shields {:2d} | VP so far {:2d} | built: {}".format(
                    seat,
                    p.wonders.name,
                    p.wonders.side,
                    p.wonders.stage,
                    len(p.wonders.step),
                    p.coin,
                    p.resource["shield"],
                    p.endGameCal(),
                    ", ".join(card.name for card in p.card),
                )
            )
        text = "\n".join(lines)
        if mode == "ansi":
            return text
        print(text)

    def close(self):
        pass
