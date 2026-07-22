import cv2
import numpy as np
from collections import deque


class ScreenFlickerDetector:

    def __init__(self):

        self.history = deque(maxlen=30)

    def reset(self):
        self.history.clear()

    def check(self, face):

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        brightness = np.mean(gray)

        self.history.append(brightness)

        if len(self.history) < 10:
            return None, "ANALYZING SCREEN"

        values = np.array(self.history)

        diff = np.diff(values)

        std = np.std(diff)

        mean_change = np.mean(np.abs(diff))

        print("\n===== SCREEN FLICKER =====")
        print("Brightness STD :", std)
        print("Brightness Change :", mean_change)
        print("==========================")

        # Tune these values after testing
        if std > 6:
         return False, "PHONE SCREEN DETECTED"

        if mean_change > 5:
         return False, "PHONE SCREEN DETECTED"

        return True, "REAL FACE"