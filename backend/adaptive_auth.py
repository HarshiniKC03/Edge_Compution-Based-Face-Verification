class AdaptiveAuth:

    def __init__(self):

        self.score = 0

    def reset(self):
        self.score = 0
       

    def add(self, passed, weight):

        if passed:
            self.score += weight

    def decision(self):
        
        print("Final Score:", self.score)

        if self.score >= 90:
            return "VERIFY"

        if self.score >= 70:
            return "EXTRA_CHALLENGE"

        return "REJECT"