import cv2
import numpy as np
from collections import deque


class ReplayDetector:

    def __init__(self):
        self.pass_count = 0
        self.prev_gray = None
        self.fail_count = 0

        self.uniform_history = deque(maxlen=5)
        self.direction_history = deque(maxlen=5)
        self.correlation_history = deque(maxlen=5)

    def check(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 160))
        
        # First frame
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return None, "ANALYZING REPLAY"

        # ----------------------------
        # Optical Flow
        # ----------------------------

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray,
            gray,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0
        )

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        mag = mag[mag > 0.3]

        if len(mag) == 0:
            self.prev_gray = gray.copy()
            return None, "ANALYZING REPLAY"

        mean_motion = np.mean(mag)
        std_motion = np.std(mag)

        uniformity = std_motion / (mean_motion + 1e-6)

        # ----------------------------
        # Direction Variance
        # ----------------------------

        direction_std = np.std(ang)

        # ----------------------------
        # Frame Correlation
        # ----------------------------

        corr = np.corrcoef(
            self.prev_gray.flatten(),
            gray.flatten()
        )[0, 1]

        # Save current frame AFTER correlation
        self.prev_gray = gray.copy()

        self.uniform_history.append(uniformity)
        self.direction_history.append(direction_std)
        self.correlation_history.append(corr)

        avg_uniformity = np.mean(self.uniform_history)
        avg_direction = np.mean(self.direction_history)
        avg_corr = np.mean(self.correlation_history)


        if len(self.uniform_history) < 5:
            return None, f"Replay {len(self.uniform_history)}/5"

        suspicious = 0
        
        # Uniform motion
        if avg_uniformity < 0.30:
            suspicious += 1

        # Motion direction too consistent
        if avg_direction < 1.00:
            suspicious += 1

        # Consecutive frames almost identical
        if mean_motion > 4.5:
          suspicious += 1

       
        if suspicious >= 2:
           self.fail_count += 1
           self.pass_count = max(0, self.pass_count - 1)
        else:
           self.pass_count += 1
           self.fail_count = max(0, self.fail_count - 1)
        
        if self.fail_count >= 2:
           return False, "REPLAY ATTACK"
        if self.pass_count >= 3:
             return True, "LIVE MOTION"
        return None, "ANALYZING REPLAY"

    def reset(self):

        self.prev_gray = None
        self.pass_count = 0
        self.fail_count = 0
        self.uniform_history.clear()
        self.direction_history.clear()
        self.correlation_history.clear()