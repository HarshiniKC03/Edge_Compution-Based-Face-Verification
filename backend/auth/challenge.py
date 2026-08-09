import random

class ChallengeManager:

    def __init__(self):

        self.challenge_list = [
    "HEAD_LEFT",
    "HEAD_RIGHT",
    "BLINK",
    "MOUTH"
]
        self.current = []
        self.index = 0

    def new(self):

        self.current = random.sample(
            self.challenge_list,
            2
        )

        self.index = 0

        print("\nSelected Challenges")
        print(self.current)

    def get(self):

        return self.current[self.index]

    def complete(self):

        self.index += 1

    def finished(self):

        return self.index >= len(self.current)

    def reset(self):

        self.current = []
        self.index = 0