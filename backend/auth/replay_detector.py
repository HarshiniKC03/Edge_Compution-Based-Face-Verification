import cv2
import numpy as np

class ReplayDetector:

    def __init__(self):
        self.previous = None

    def check(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.previous is None:
            self.previous = gray
            return True, "REPLAY CHECK"

        diff = cv2.absdiff(gray, self.previous)

        motion = np.mean(diff)

        self.previous = gray

        print("Replay Motion:", motion)

        if motion < 1.5:
            return False, "REPLAY ATTACK DETECTED"

        return True, "NO REPLAY"

    def reset(self):
        self.previous = None