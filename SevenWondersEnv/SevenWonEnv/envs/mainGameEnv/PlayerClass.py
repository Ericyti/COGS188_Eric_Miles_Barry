from collections import deque

from SevenWonEnv.envs.mainGameEnv.resourceClass import Resource
from SevenWonEnv.envs.mainGameEnv.cardClass import Card
from SevenWonEnv.envs.mainGameEnv.stageClass import Stage
from SevenWonEnv.envs.mainGameEnv import mainHelper
import operator

# Option action codes (option = [card, leftCost, rightCost, action(, stage)]).
DISCARD = -1
BUILD = 0
BUILD_FREE = 1  # Olympia A: build one structure per age for free
WONDER = 2

TRADABLE_COLORS = ("brown", "grey")  # only these cards (plus the board's starting resource) can be bought
COMMERCIAL_EFFECTS = frozenset(["brownOneCoinOneVP", "yellowOneCoinOneVP", "stageThreeCoinOneVP", "greyTwoCoinTwoVP"])
SCORE_CATEGORIES = ("military", "treasury", "wonder", "civilian", "commercial", "guild", "science")


def _vpOf(getResource):
    """Victory points printed directly on a card / wonder stage reward."""
    if getResource["type"] == "VP":
        return getResource["amount"]
    if getResource["type"] == "mixed":
        return sum(_vpOf(r) for r in getResource["resource"])
    return 0


class ResourceBFS:
    def __init__(self, accuArr, remainArr):
        self.accuArr = accuArr
        self.remainArr = remainArr


class Player:
    def __init__(self, playerNumber, totalPlayer, person):
        self.player = playerNumber
        self.card = []
        self.choosecard = []
        self.chooseStage = []
        self.coin = 3
        self.warVP = 0
        self.warLoseVP = 0
        self.color = dict.fromkeys(["brown", "grey", "blue", "yellow", "red", "green", "purple"], 0)
        self.eastTradePrices = dict.fromkeys(["wood", "clay", "ore", "stone", "papyrus", "glass", "loom"], 2)
        self.westTradePrices = self.eastTradePrices.copy()
        self.resource = dict.fromkeys(
            [
                "wood",
                "clay",
                "ore",
                "stone",
                "papyrus",
                "glass",
                "loom",
                "compass",
                "wheel",
                "tablet",
                "shield",
            ],
            0,
        )
        self.VP = 0
        self.wonders = None
        self.left = (playerNumber - 2) % totalPlayer + 1
        self.right = playerNumber % totalPlayer + 1
        self.hand = []
        self.lastPlayColor = None
        self.lastPlayEffect = None
        self.endAgeEffect = []
        self.endGameEffect = []
        self.personality = person
        self.freeStructure = False
        self.endTurnEffect = None

    def assignPersonality(self, personality):
        self.personality = personality

    def assignWonders(self, wonder):
        self.wonders = wonder
        beginRes = wonder.beginResource
        self.resource[beginRes.resource] += beginRes.amount

    def assignLeftRight(self, leftPlayer, rightPlayer):
        self.left = leftPlayer
        self.right = rightPlayer

    def printPlayer(self):
        print(self.__dict__)
        self.wonders.printWonder()
        for card in self.card:
            print(card.name, end=" ")

    def assignHand(self, hand):
        self.hand = hand

    def cardExist(self, name):
        for singleCard in self.card:
            if singleCard.name == name:
                return True
        return False

    # ------------------------------------------------------------------ trading
    def tradableAmount(self, resourceType):
        """Most units of `resourceType` a neighbour could buy from this city, looking at that type alone.

        Only the board's starting resource and brown/grey cards can be bought (forum, caravansery and
        wonder stages produce resources for their owner only). `self.resource` holds exactly those fixed
        resources, plus one unit per brown/grey "choose one" card that can produce the type.
        A "choose one" card is counted for every type it can make, so this is an upper bound per type;
        `neighbourCost` makes sure each such card is sold only once in a purchase.
        """
        amount = self.resource[resourceType]
        for card in self.choosecard:
            if card.color in TRADABLE_COLORS:
                if any(choose["type"] == resourceType for choose in card.getResource["resource"]):
                    amount += 1
        return amount

    def resourceExist(self, resourceType):  # kept for backwards compatibility
        return self.tradableAmount(resourceType) > 0

    def checkLeftRight(self, amount, resourceType):
        """Cheapest way to buy `amount` units of `resourceType` from the neighbours (one resource type only;
        a purchase of several types goes through `neighbourCost`).

        Returns (leftCost, rightCost), or None if the neighbours cannot supply that many.
        Buys from the cheaper neighbour first (left on ties) and splits across both when needed.
        """
        leftPrice = self.westTradePrices[resourceType]
        rightPrice = self.eastTradePrices[resourceType]
        leftHave = self.left.tradableAmount(resourceType)
        rightHave = self.right.tradableAmount(resourceType)
        if leftHave + rightHave < amount:
            return None
        if leftPrice <= rightPrice:
            fromLeft = min(amount, leftHave)
            fromRight = amount - fromLeft
        else:
            fromRight = min(amount, rightHave)
            fromLeft = amount - fromRight
        return fromLeft * leftPrice, fromRight * rightPrice

    def neighbourCost(self, remainArr):
        """Cheapest (leftCost, rightCost) to buy every Resource in `remainArr` from the neighbours, or None.

        A neighbour sells its fixed brown/grey/starting units plus ONE unit per brown/grey "choose one" card,
        so a Clay Pit (clay or ore) can supply clay or ore in a purchase, not both. Every way of using those
        cards is tried; whatever is still missing is bought from fixed production, cheaper neighbour first
        (left on ties).
        """
        need = {}
        for res in remainArr:
            if res.amount > 0:
                need[res.resource] = need.get(res.resource, 0) + res.amount
        if not need:
            return 0, 0
        cards = []  # (side, options): side 0 = left, 1 = right
        for side, neighbour in ((0, self.left), (1, self.right)):
            for card in neighbour.choosecard:
                if card.color in TRADABLE_COLORS:
                    options = [c["type"] for c in card.getResource["resource"] if c["type"] in need]
                    if options:
                        cards.append((side, options))
        prices = (self.westTradePrices, self.eastTradePrices)
        best = [None]

        def buyFixed(cost):
            cost = list(cost)
            for resourceType, amount in need.items():
                if amount <= 0:
                    continue
                order = (0, 1) if prices[0][resourceType] <= prices[1][resourceType] else (1, 0)
                for side in order:
                    neighbour = self.left if side == 0 else self.right
                    take = min(amount, neighbour.resource[resourceType])
                    cost[side] += take * prices[side][resourceType]
                    amount -= take
                if amount > 0:
                    return None
            return cost

        def search(i, cost):
            if best[0] is not None and cost[0] + cost[1] >= best[0][0] + best[0][1]:
                return
            if i == len(cards):
                total = buyFixed(cost)
                if total is not None and (best[0] is None or total[0] + total[1] < best[0][0] + best[0][1]):
                    best[0] = (total[0], total[1])
                return
            side, options = cards[i]
            for resourceType in options:
                if need[resourceType] > 0:
                    need[resourceType] -= 1
                    bought = list(cost)
                    bought[side] += prices[side][resourceType]
                    search(i + 1, bought)
                    need[resourceType] += 1
            search(i + 1, cost)  # or don't buy from this card

        search(0, [0, 0])
        return best[0]

    def addiResComp(self, targetArr, curResArr):
        """Resources still missing from `targetArr` after using `curResArr` (does not mutate inputs)."""
        need = {target.resource: target.amount for target in targetArr}
        for res in curResArr:
            if res.resource in need:
                need[res.resource] -= res.amount
        return [Resource(name, amount) for name, amount in need.items() if amount > 0]

    def BFS(self, targetArray, resourceArray):
        """Search over the player's "choose one" resources to minimise what must be bought.

        Returns the cheapest (leftCost, rightCost), or None if the missing resources cannot be bought.
        """
        needed = {target.resource for target in targetArray}
        # Only branch on choice cards that can produce something we need, and only on those options.
        choiceSets = []
        for chooseSource in resourceArray:
            useful = [res for res in chooseSource.getResource["resource"] if res["type"] in needed]
            if useful:
                choiceSets.append(useful)
        best = None
        queue = deque([ResourceBFS([], choiceSets)])
        while queue:
            node = queue.popleft()
            remainArr = self.addiResComp(targetArray, node.accuArr)
            cost = self.neighbourCost(remainArr)
            feasible = cost is not None
            if feasible:
                left, right = cost
            if feasible and (best is None or left + right < best[0] + best[1]):
                best = (left, right)
                if left + right == 0:
                    return best
            if node.remainArr:
                for res in node.remainArr[0]:
                    queue.append(ResourceBFS(node.accuArr + [mainHelper.resBuild(res)], node.remainArr[1:]))
        return best

    # ------------------------------------------------------------------ costs
    def chainSatisfied(self, card):
        """True if `card` can be built for free because its prerequisite structure is already built."""
        payRes = card.payResource
        if payRes["type"] != "choose":
            return False
        prerequisite = payRes["resource"][0]["name"]
        names = prerequisite if isinstance(prerequisite, list) else [prerequisite]  # forum lists two
        return any(self.cardExist(name) for name in names)

    def resourceCost(self, card):
        """The payResource that actually has to be paid (None if built for free through a chain)."""
        payRes = card.payResource
        if payRes["type"] == "choose":
            if self.chainSatisfied(card):
                return None
            payRes = payRes["resource"][1]
        return payRes

    def coinCost(self, card):
        """Coins paid to the bank (some Age I brown cards cost 1 coin)."""
        payRes = self.resourceCost(card)
        if payRes is not None and payRes["type"] == "coin":
            return payRes["amount"]
        return 0

    def playable(self, card):
        """Trading cost to build `card` (or a wonder Stage): (leftCost, rightCost), or (-1, -1) if impossible."""
        payRes = self.resourceCost(card)
        if payRes is None or payRes["type"] == "none":
            return 0, 0
        if payRes["type"] == "coin":
            if self.coin >= payRes["amount"]:
                return 0, 0
            return -1, -1
        missResource = {}
        requirements = payRes["resource"] if payRes["type"] == "mixed" else [payRes]
        for res in requirements:
            if self.resource[res["type"]] < res["amount"]:
                missResource[res["type"]] = res["amount"] - self.resource[res["type"]]
        if len(missResource) == 0:
            return 0, 0
        missResource = dict(sorted(missResource.items(), key=operator.itemgetter(1), reverse=True))
        missArr = [Resource(name, amount) for name, amount in missResource.items()]
        best = self.BFS(missArr, self.choosecard + self.chooseStage)
        if best is None or best[0] + best[1] > self.coin:
            return -1, -1
        return best

    def nextStage(self):
        """The next wonder Stage to build, or None if the wonder is complete."""
        return self.wonders.step.get(self.wonders.stage + 1)

    def getOptions(self):
        """All legal options for a normal turn, each as [card, leftCost, rightCost, action(, stage)].

        action: -1 discard for 3 coins, 0 build (paying), 1 build for free (Olympia A), 2 build next wonder stage.
        A structure that is already in the city cannot be built again.
        """
        choices = []
        for card in self.hand:
            choices.append([card, 0, 0, DISCARD])
        for card in self.hand:
            if self.cardExist(card.name):
                continue
            left, right = self.playable(card)
            if left != -1 and right != -1:
                choices.append([card, left, right, BUILD])
        if self.freeStructure:
            for card in self.hand:
                if not self.cardExist(card.name):
                    choices.append([card, 0, 0, BUILD_FREE])
        stage = self.nextStage()
        if stage is not None:
            left, right = self.playable(stage)
            if left != -1 and right != -1:
                for card in self.hand:
                    choices.append([card, left, right, WONDER, stage])
        return choices

    def findCardFromHand(self, cardName):
        for card in self.hand:
            if card.name == cardName:
                return card
        return None

    # ------------------------------------------------------------------ effects
    def activateEffect(self, effect):
        if effect == "freeStructure":
            self.freeStructure = True
            self.endAgeEffect.append(effect)
        elif effect == "playSeventhCard":
            self.endAgeEffect.append(effect)
        elif effect == "buildDiscarded":
            self.endTurnEffect = effect
        elif effect == "sideTradingRaws":
            self.activateEffect("eastTradingRaws")
            self.activateEffect("westTradingRaws")
        elif effect == "eastTradingRaws":
            self.eastTradePrices["wood"] = 1
            self.eastTradePrices["clay"] = 1
            self.eastTradePrices["ore"] = 1
            self.eastTradePrices["stone"] = 1
        elif effect == "westTradingRaws":
            self.westTradePrices["wood"] = 1
            self.westTradePrices["clay"] = 1
            self.westTradePrices["ore"] = 1
            self.westTradePrices["stone"] = 1
        elif effect == "sideManuPosts":
            self.eastTradePrices["papyrus"] = 1
            self.eastTradePrices["glass"] = 1
            self.eastTradePrices["loom"] = 1
            self.westTradePrices["papyrus"] = 1
            self.westTradePrices["glass"] = 1
            self.westTradePrices["loom"] = 1
        elif effect == "threeBrownOneCoin":  # vineyard
            self.coin += self.left.color["brown"] + self.color["brown"] + self.right.color["brown"]
        elif effect == "threeGreyTwoCoin":  # bazar
            self.coin += 2 * (self.left.color["grey"] + self.color["grey"] + self.right.color["grey"])
        elif effect == "brownOneCoinOneVP":
            self.coin += self.color["brown"]
            self.endGameEffect.append(effect)
        elif effect == "yellowOneCoinOneVP":
            self.coin += self.color["yellow"]
            self.endGameEffect.append(effect)
        elif effect == "stageThreeCoinOneVP":
            self.coin += self.wonders.stage * 3
            self.endGameEffect.append(effect)
        elif effect == "greyTwoCoinTwoVP":
            self.coin += self.color["grey"] * 2
            self.endGameEffect.append(effect)
        else:  # guild effects and copyPurpleNeighbor are scored at the end of the game
            self.endGameEffect.append(effect)

    def VPFromSide(self, col, mult):
        return (self.left.color[col] + self.right.color[col]) * mult

    def VPFromEffect(self, effect):
        if effect == "sideBrownOneVP":
            return self.VPFromSide("brown", 1)
        elif effect == "sideGreyTwoVP":
            return self.VPFromSide("grey", 2)
        elif effect == "sideYellowOneVP":
            return self.VPFromSide("yellow", 1)
        elif effect == "sideGreenOneVP":
            return self.VPFromSide("green", 1)
        elif effect == "sideRedOneVP":
            return self.VPFromSide("red", 1)
        elif effect == "sideBlueOneVP":  # magistrates guild
            return self.VPFromSide("blue", 1)
        elif effect == "sideDefeatOneVP":
            return self.left.warLoseVP + self.right.warLoseVP
        elif effect == "allStagesOneVP":  # builders guild: own and both neighbours' wonder stages
            return self.wonders.stage + self.left.wonders.stage + self.right.wonders.stage
        elif effect == "brownGreyPurpleOneVP":
            return self.color["brown"] + self.color["grey"] + self.color["purple"]
        elif effect == "brownOneCoinOneVP":
            return self.color["brown"]
        elif effect == "yellowOneCoinOneVP":
            return self.color["yellow"]
        elif effect == "stageThreeCoinOneVP":
            return self.wonders.stage
        elif effect == "greyTwoCoinTwoVP":
            return self.color["grey"] * 2
        else:
            return 0

    # ------------------------------------------------------------------ scoring
    def scienceVP(self, chooseScience):
        """Science points, assigning each of `chooseScience` wild symbols to maximise the score."""
        best = 0
        for addCom in range(chooseScience + 1):
            for addWheel in range(chooseScience - addCom + 1):
                addTab = chooseScience - addCom - addWheel
                compass = self.resource["compass"] + addCom
                wheel = self.resource["wheel"] + addWheel
                tablet = self.resource["tablet"] + addTab
                best = max(best, compass**2 + wheel**2 + tablet**2 + min(compass, wheel, tablet) * 7)
        return best

    def wildScienceCount(self):
        """Number of "any science symbol" sources: Scientists Guild and Babylon's science stage."""
        count = 0
        for card in self.choosecard:
            if card.getResource["type"] == "choose" and card.getResource["resource"][0]["type"] == "compass":
                count += 1
        for i in range(1, self.wonders.stage + 1):
            getRes = self.wonders.step[i].getResource
            if getRes["type"] == "choose" and getRes["resource"][0]["type"] == "compass":
                count += 1
        return count

    def scoreBreakdown(self):
        """Victory points by category (sums to endGameCal())."""
        military = self.warVP - self.warLoseVP
        treasury = self.coin // 3
        wonder = sum(_vpOf(self.wonders.step[i].getResource) for i in range(1, self.wonders.stage + 1))
        civilian = sum(_vpOf(card.getResource) for card in self.card if card.color == "blue")
        commercial = sum(self.VPFromEffect(e) for e in self.endGameEffect if e in COMMERCIAL_EFFECTS)
        guild = sum(
            self.VPFromEffect(e)
            for e in self.endGameEffect
            if e not in COMMERCIAL_EFFECTS and e != "copyPurpleNeighbor"
        )
        wild = self.wildScienceCount()
        science = self.scienceVP(wild)
        if "copyPurpleNeighbor" in self.endGameEffect:  # Olympia B: copy one neighbouring guild
            bestCopy = 0
            canCopyScientists = False
            for card in self.left.card + self.right.card:
                if card.color != "purple":
                    continue
                if card.name == "scientists guild":
                    canCopyScientists = True
                else:
                    bestCopy = max(bestCopy, self.VPFromEffect(card.getResource["effect"]))
            copyScience = self.scienceVP(wild + 1) if canCopyScientists else -1
            if copyScience > science + bestCopy:
                science = copyScience
            else:
                guild += bestCopy
        return {
            "military": military,
            "treasury": treasury,
            "wonder": wonder,
            "civilian": civilian,
            "commercial": commercial,
            "guild": guild,
            "science": science,
        }

    def endGameCal(self):
        return sum(self.scoreBreakdown().values())

    # ------------------------------------------------------------------ playing cards
    def deleteCardFromHand(self, card):
        for i, held in enumerate(self.hand):
            if held is card:
                del self.hand[i]
                return 1
        for i, held in enumerate(self.hand):
            if held.name == card.name:
                del self.hand[i]
                return 1
        return -1

    def addedCardSys(self, cardGetResource, selectedCard):
        if cardGetResource["type"] == "choose":
            if isinstance(selectedCard, Stage):
                self.chooseStage.append(selectedCard)
            else:
                self.choosecard.append(selectedCard)
        elif cardGetResource["type"] == "VP":
            self.VP += cardGetResource["amount"]
        elif cardGetResource["type"] == "coin":
            self.coin += cardGetResource["amount"]
        elif cardGetResource["type"] != "effect":
            self.resource[cardGetResource["type"]] += cardGetResource["amount"]
        else:
            self.activateEffect(cardGetResource["effect"])
            self.lastPlayEffect = cardGetResource["effect"]

    def gain(self, source):
        """Apply what a built Card or wonder Stage produces."""
        getRes = source.getResource
        if getRes["type"] == "mixed":
            for res in getRes["resource"]:
                if res["type"] == "mixed":
                    for innerRes in res["resource"]:
                        self.addedCardSys(innerRes, source)
                else:
                    self.addedCardSys(res, source)
        else:
            self.addedCardSys(getRes, source)

    def placeOption(self, selectedCard, removeFromHand=True):
        """Phase 1 of resolving an option: take the card out of hand and put it in the city / under the wonder.

        Returns the built Card or Stage (None for a discard). Payment is handled by the caller.
        """
        card = selectedCard[0]
        action = selectedCard[3]
        if removeFromHand:
            self.deleteCardFromHand(card)
        if action == DISCARD:
            return None
        if action == WONDER:
            stage = self.nextStage()
            self.wonders.stage += 1
            return stage
        if action == BUILD_FREE:
            self.freeStructure = False
        self.card.append(card)
        self.color[card.color] += 1
        self.lastPlayColor = card.color
        return card

    def gainFromOption(self, selectedCard, placed):
        """Phase 2 of resolving an option: collect coins / resources / effects."""
        self.lastPlayEffect = None
        if selectedCard[3] == DISCARD:
            self.coin += 3
        else:
            self.gain(placed)

    def playChosenCard(self, selectedCard, removeFromHand=True):
        """Place an option and apply its effects (does not pay costs). Returns (card, action)."""
        placed = self.placeOption(selectedCard, removeFromHand)
        self.gainFromOption(selectedCard, placed)
        return selectedCard[0], selectedCard[3]

    def playChosenCardFake(self, selectedCard):
        """Like playChosenCard but leaves the hand untouched (used for lookahead on a copied player)."""
        return self.playChosenCard(selectedCard, removeFromHand=False)

    def playFromEffect(self, cardList, effect, age):  # playSeventhCard or buildDiscarded
        if effect == "playSeventhCard":
            self.hand = [cardList[0]]
            choices = self.getOptions()
        elif effect == "buildDiscarded":
            choices = [[card, 0, 0, BUILD] for card in cardList if not self.cardExist(card.name)]
            if not choices:
                return None, None
        else:
            raise ValueError("unknown effect: {}".format(effect))
        selectedCard = choices[self.personality.make_choice(player=self, age=age, options=choices)]
        if effect == "buildDiscarded":
            self.hand.append(selectedCard[0])
        return self.playChosenCard(selectedCard)

    def playCard(self, age):
        """Ask this player's personality for an option and play it (standalone use; the env pays costs itself)."""
        self.lastPlayEffect = None
        self.endTurnEffect = None
        choices = self.getOptions()
        selectedCard = choices[self.personality.make_choice(player=self, age=age, options=choices)]
        return self.playChosenCard(selectedCard)
