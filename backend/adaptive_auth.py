class AdaptiveAuth:

    def __init__(self):
        self.score = 0

    def reset(self):
        self.score = 0

    def add(self, passed, weight):
        if passed:
            self.score += weight

    def decision(self, liveness_score):

        print("Adaptive Score :", self.score)
        print("MiniFASNet Score :", liveness_score)

        # Only reject obvious spoofs
        if liveness_score < 0.90:
            return "REJECT"

        return "VERIFY"