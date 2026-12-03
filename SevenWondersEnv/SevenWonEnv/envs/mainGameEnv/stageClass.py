class Stage:
    def __init__(self, number, payResource, getResource):
        self.stage = number
        self.payResource = payResource
        self.getResource = getResource

    # Stages are immutable (the built-stage counter lives on Wonder), so copies can share them.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return "Stage({})".format(self.stage)

    def printStage(self):
        print("step:" + str(self.stage))
        print(self.payResource)
        print(self.getResource)
