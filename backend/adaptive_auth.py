class AdaptiveAuth:

    def __init__(self):
        self.score = 0
        self.components = {}

    def reset(self):
        self.score = 0
        self.components = {}

    def add(self, passed, weight, name="Unknown"):

        if passed:
            self.score += weight
            self.components[name] = weight
        else:
            self.components[name] = 0

    def decision(self, liveness_score):

        print("\n========== ADAPTIVE AUTH ==========")

        for name, points in self.components.items():
            print(f"{name:<20}: +{points}")

        print("-----------------------------------")
        print(f"TOTAL SCORE          : {self.score}")
        print(f"MINIFASNET SCORE     : {liveness_score:.6f}")
        print("===================================")

        # Reject only when MiniFASNet
        # indicates a strong spoof
        if liveness_score < 0.90:
            return "REJECT"

        return "VERIFY"