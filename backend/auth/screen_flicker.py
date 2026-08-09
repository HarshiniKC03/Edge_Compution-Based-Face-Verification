import cv2
import numpy as np
from collections import deque


class ScreenFlickerDetector:

    def __init__(self):

        # Keep history across frames
        self.history = deque(maxlen=20)

    def reset(self):
        self.history.clear()

    def check(self, face):

        if face is None or face.size == 0:
            return False, "INVALID FACE"

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        # ---------------------------------
        # Brightness Flicker
        # ---------------------------------

        brightness = np.mean(gray)

        self.history.append(brightness)

        if len(self.history) < 20:
            return None, "ANALYZING SCREEN"

        values = np.array(self.history)

        diff = np.diff(values)

        std = np.std(diff)

        mean_change = np.mean(np.abs(diff))

        flicker = (
            std > 4.5 or
            mean_change > 3.5
        )

        # ---------------------------------
        # Screen Border Detection
        # ---------------------------------

        edges = cv2.Canny(gray, 80, 180)

        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=50,
            minLineLength=60,
            maxLineGap=10
        )

        horizontal = 0
        vertical = 0

        if lines is not None:

            for line in lines:

                x1, y1, x2, y2 = line[0]

                if abs(y1 - y2) < 5:
                    horizontal += 1

                if abs(x1 - x2) < 5:
                    vertical += 1

        border = (
            horizontal >= 5 and
            vertical >= 5
        )

        # ---------------------------------
        # Decision
        # ---------------------------------


        # Brightness flicker is the strongest cue
        if flicker:
            self.reset()
            return False, "PHONE SCREEN DETECTED"

        # Border only if very strong
        if border:
            self.reset()
            return False, "PHONE SCREEN DETECTED"

        # Keep only the last 10 brightness values
        # so detection continues smoothly
        while len(self.history) > 10:
            self.history.popleft()

        return True, "REAL FACE"