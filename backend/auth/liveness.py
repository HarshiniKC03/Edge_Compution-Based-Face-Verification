import cv2
import numpy as np
from collections import deque
import os
import sys

ANTI_SPOOF_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "Silent-Face-Anti-Spoofing-master"
    )
)

if ANTI_SPOOF_PATH not in sys.path:
    sys.path.insert(0, ANTI_SPOOF_PATH)

from src.anti_spoof_predict import AntiSpoofPredict
from config import REAL_THRESHOLD
import os
from collections import deque


PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "Silent-Face-Anti-Spoofing-master",
    "resources",
    "anti_spoof_models",
    "2.7_80x80_MiniFASNetV2.pth"
)
MODEL_PATH = os.path.abspath(MODEL_PATH)
class LivenessDetector:

    def __init__(self):

        print("Loading MiniFASNet...")
        self.real_frames = 0
        self.spoof_frames = 0
        self.model = AntiSpoofPredict(0)
        self.model._load_model(MODEL_PATH)

        print("MiniFASNet Loaded")


    def check(self, face):

      try:
        face = cv2.resize(face, (80,80))
      except:
        return False, 0.0

      prediction = self.model.predict(
        face,
        model_path=None
      )

      spoof_score = float(prediction[0][0])
      real_score = float(prediction[0][1])

    # Good frame
      # Good frame
      if real_score >= REAL_THRESHOLD:
         self.real_frames += 1
         self.spoof_frames = 0
      else:
         self.spoof_frames += 1

    # Liveness Passed
      if self.real_frames >= 3:

        self.real_frames = 0
        self.spoof_frames = 0

        return True, real_score

    # Confirmed Spoof
      if self.spoof_frames >= 3:

        self.real_frames = 0
        self.spoof_frames = 0

        return False, real_score

    # Still checking
      return None, real_score
    
    def check_single(self, face):
        try:
          face = cv2.resize(face, (80, 80))
        except:
          return False, 0.0

        prediction = self.model.predict(
         face,
         model_path=None
        )

        spoof_score = float(prediction[0][0])
        real_score = float(prediction[0][1])
        
        print("\n===== MiniFASNet =====")
        print("Spoof Score:", spoof_score)
        print("Real Score :", real_score)
        print("Real Frames:", self.real_frames)
        print("Spoof Frames:", self.spoof_frames)
        print("======================")
        if spoof_score > real_score:
          return False, real_score

        return True, real_score
    def reset(self):
     self.real_frames = 0
     self.spoof_frames = 0