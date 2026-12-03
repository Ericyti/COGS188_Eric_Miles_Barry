class Card:
    def __init__(self, name, color, payResource, getResource):
        self.name = name
        self.color = color
        self.payResource = payResource
        self.getResource = getResource

    # Cards are never mutated after creation, so copies of a game state can share them.
    # This keeps env.clone() (used by search agents) cheap.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return "Card({!r}, {})".format(self.name, self.color)

    def printCard(self):
        print("name:" + self.name)
        print(self.payResource)
        print(self.getResource)
