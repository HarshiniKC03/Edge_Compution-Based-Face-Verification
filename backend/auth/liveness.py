import cv2
import numpy as np
from collections import deque
import os
import sys
import numpy as np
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

MODEL1_PATH = os.path.join(
    PROJECT_DIR,
    "Silent-Face-Anti-Spoofing-master",
    "resources",
    "anti_spoof_models",
    "2.7_80x80_MiniFASNetV2.pth"
)

MODEL2_PATH = os.path.join(
    PROJECT_DIR,
    "Silent-Face-Anti-Spoofing-master",
    "resources",
    "anti_spoof_models",
    "4_0_0_80x80_MiniFASNetV1SE.pth"
)

MODEL1_PATH = os.path.abspath(MODEL1_PATH)
MODEL2_PATH = os.path.abspath(MODEL2_PATH)

class LivenessDetector:

  def __init__(self):

        print("Loading MiniFASNet...")
        self.real_frames = 0
        self.spoof_frames = 0
        self.model1 = AntiSpoofPredict(0)
        self.model1._load_model(MODEL1_PATH)

        self.model2 = AntiSpoofPredict(0)
        self.model2._load_model(MODEL2_PATH)
        self.score_history = deque(maxlen=3)
        print("MiniFASNet Loaded")


  def check(self, face):

    try:
        face = cv2.resize(face, (80, 80))
    except:
        return False, 0.0

    pred1 = self.model1.predict(face, model_path=None)
    pred2 = self.model2.predict(face, model_path=None)

    real1 = float(pred1[0][1])
    spoof1 = float(pred1[0][0])

    real2 = float(pred2[0][1])
    spoof2 = float(pred2[0][0])

    # Weighted Ensemble
    # Ensemble
    real_score = max(real1, 0.8 * real1 + 0.2 * real2)
    spoof_score = min(spoof1, 0.8 * spoof1 + 0.2 * spoof2)
    
    self.score_history.append(real_score)
    avg_score = np.mean(self.score_history)
    # Decision
    # Strong confidence from Model1
    if real1 >= 0.95:
     self.real_frames += 1
     self.spoof_frames = 0

# Ensemble confidence
    elif avg_score >= 0.88:
     self.real_frames += 1
     self.spoof_frames = 0

# Obvious spoof
    elif spoof_score > real_score:
     self.real_frames = 0
     self.spoof_frames += 1

# Uncertain frame (don't immediately reject)
    else:
     return None, avg_score

    if self.real_frames >= 2:
        return True, avg_score

    if self.spoof_frames >= 2:
        return False, avg_score

    return None, avg_score
    
  def check_single(self, face):

    try:
        face = cv2.resize(face, (80, 80))
    except:
        return False, 0.0

    pred1 = self.model1.predict(face, model_path=None)
    pred2 = self.model2.predict(face, model_path=None)

    real1 = float(pred1[0][1])
    spoof1 = float(pred1[0][0])

    real2 = float(pred2[0][1])
    spoof2 = float(pred2[0][0])

    real_score = max(real1, 0.8 * real1 + 0.2 * real2)
    spoof_score = min(spoof1, 0.8 * spoof1 + 0.2 * spoof2)

    return real_score > spoof_score, real_score
  
  def reset(self):
        self.real_frames = 0
        self.spoof_frames = 0
        self.score_history.clear()