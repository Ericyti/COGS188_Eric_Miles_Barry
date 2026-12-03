from SevenWonEnv.envs.mainGameEnv.cardClass import Card
from SevenWonEnv.envs.mainGameEnv.resourceClass import Resource
import random


def resBuild(cardJSON):
    return Resource(cardJSON["type"], cardJSON["amount"])


def filterPlayer(jsonCard, playerNum, rng=random):
    """Collect the cards used with `playerNum` players. Picks playerNum + 2 random guilds.

    Fork note: no longer mutates `jsonCard` (it used to shuffle and truncate the guild list in place).
    """
    jsonString = {}
    start = 3
    while start <= playerNum:
        name = str(start) + "players"
        for color in jsonCard[name].keys():
            cards = list(jsonCard[name][color])
            if color == "purple":
                rng.shuffle(cards)
                cards = cards[0 : playerNum + 2]
            if color not in jsonString:
                jsonString[color] = []
            jsonString[color] += cards
        start += 1
    return jsonString


def buildCard(name, color, payResource, getResource):
    return Card(name, color, payResource, getResource)


def rotateHand(playerList, age):
    handList = []
    for i in range(1, len(playerList) + 1):
        handList.append(playerList[i].hand)
    if age % 2 == 1:
        handList = handList[-1:] + handList[:-1]
    else:
        handList = handList[1:] + handList[:1]
    for i in range(1, len(playerList) + 1):
        playerList[i].assignHand(handList[i - 1])


def battle(player1, player2, age):
    """Resolve one military conflict between neighbours at the end of `age`.

    Winner gets 1/3/5 VP (Age I/II/III), loser gets a defeat token (-1 VP), ties give nothing.
    Fork note: defeats are now counted in `warLoseVP` (previously `warVP -= 1`), because
    endGameCal subtracts warLoseVP and the Strategists Guild counts neighbours' defeat tokens.
    """
    winPts = 2 * age - 1
    winner = None
    loser = None
    if player1.resource["shield"] > player2.resource["shield"]:
        winner = player1
        loser = player2
    elif player1.resource["shield"] < player2.resource["shield"]:
        winner = player2
        loser = player1
    if winner is not None:
        winner.warVP += winPts
        loser.warLoseVP += 1
