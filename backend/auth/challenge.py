import random


class ChallengeManager:

    def __init__(self):

        self.current = None

    def new(self):

        self.current = random.choice([

            "BLINK",

            "HEAD",

            "EYE_GAZE",

            "MOUTH"

        ])

        return self.current
    
    def get(self):

        return self.current

    def reset(self):

        self.current = None