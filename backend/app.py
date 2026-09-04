import warnings
warnings.filterwarnings("ignore")

import os
import sys
import cv2
import numpy as np
import sqlite3
import pickle
import base64
import hashlib
import json
import time
import hmac
import secrets
import threading

import torch
from torchvision import transforms

from collections import deque
from types import SimpleNamespace

from flask import Flask, request, jsonify
from flask_cors import CORS

import mediapipe as mp
# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# PROJECT directory
PROJECT_ROOT = os.path.abspath(
    os.path.join(PROJECT_DIR, "..")
)

# Silent-Face-Anti-Spoofing-master directory
FACE_DIR = os.path.join(
    PROJECT_ROOT,
    "Silent-Face-Anti-Spoofing-master"
)

# Pretrained temporal replay model
TEMPORAL_MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "Face-Anti-Spoofing-main"
)

TEMPORAL_CHECKPOINT = os.path.join(
    PROJECT_DIR,
    "pretrained",
    "Task2_last_checkpoint.pkl"
)

# Add the anti-spoof projects to Python path
if FACE_DIR not in sys.path:
    sys.path.insert(0, FACE_DIR)

if TEMPORAL_MODEL_DIR not in sys.path:
    sys.path.insert(0, TEMPORAL_MODEL_DIR)

print("PROJECT_DIR :", PROJECT_DIR)
print("PROJECT_ROOT:", PROJECT_ROOT)
print("FACE_DIR    :", FACE_DIR)


# ============================================================
# PROJECT IMPORTS
# ============================================================

from cancelable_transform import create_cancelable_template
from security.tee.secure_engine import secure_verify

from recognition import FaceRecognizer
from auth.quality import FaceQuality
from auth.liveness import LivenessDetector
from auth.blink import BlinkDetector
from auth.depth_liveness import DepthLiveness
from auth.texture_analysis import TextureAnalysis

from adaptive_auth import AdaptiveAuth
from model_task2 import CNN_RNN



# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)
CORS(app)


# ============================================================
# GLOBAL AUTHENTICATION STATE
# ============================================================

auth_state = "LIVENESS"

quality_checked = False
screen_checked = False
screen_attack = False

# Prevent trust-score components from being added more than once
liveness_score_added = False
blink_score_added = False
quality_score_added = False
screen_score_added = False

last_liveness_score = None
liveness_passed = False

blink_verified = False

auth_start = 0

embeddings = deque(maxlen=2)

GOOD_FRAMES_REQUIRED = 1

last_capture = 0


# ============================================================
# AUTHENTICATION TIMING
# ============================================================
# All timing uses time.perf_counter() for monotonic measurements.
# Wall time includes gaps between browser requests. Processing time
# measures only CPU/model work. Parallel stages are NOT added together.

auth_start = 0.0

# Screen timing
screen_stage_start = None
screen_processing_total = 0.0
screen_frame_count = 0
screen_wall_time = 0.0

# Liveness timing
liveness_stage_start = None
liveness_wall_time = 0.0
liveness_inference_total = 0.0
liveness_inference_count = 0

# Blink timing
blink_stage_start = None
blink_wall_time = 0.0
blink_processing_total = 0.0
blink_processing_count = 0

# Collection / verification timing
collect_start = None
collect_wall_time = 0.0
verify_start = None
verify_wall_time = 0.0

# ============================================================
# FAST FACE TRACKING CACHE
# ============================================================
face_cache = None
face_cache_crop = None

# ============================================================
# MEDIAPIPE FACE MESH
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# PRETRAINED TEMPORAL REPLAY / VIDEO REPLAY DETECTOR V9
# ============================================================
# Task2 model:
#   11 consecutive face crops -> MobileNetV2 + 2-layer BiLSTM
#   0 = REAL, 1 = PRINT, 2 = REPLAY
#
# V9 fixes the single-window acceptance bug:
#   - Window #1 is NEVER a final REAL decision.
#   - Window #2 is evaluated after 5 additional frames.
#   - Two windows are fused before REAL is certified.
#   - Strong PRINT/REPLAY is rejected immediately.
#   - Ambiguous final results fail closed.
#
# IMPORTANT:
#   total_frames is separate from the deque length. The deque stores
#   only the latest 11 frames, while total_frames tracks how many
#   authentication frames have actually arrived.

class VideoReplayDetector:

    LABELS = {
        0: "REAL",
        1: "PRINT",
        2: "REPLAY"
    }

    def __init__(self):
        self.sequence_length = 11
        self.sequence = deque(maxlen=self.sequence_length)

        self.required_windows = 2
        self.second_window_after = 16

        self.total_frames = 0
        self.completed_windows = 0

        self.prediction = None
        self.certified = False
        self.confidence = 0.0
        self.probabilities = None

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if not os.path.exists(TEMPORAL_CHECKPOINT):
            raise FileNotFoundError(
                "Temporal replay checkpoint not found: "
                + TEMPORAL_CHECKPOINT
            )

        print("Loading Pretrained Temporal Replay Model...")
        print("Temporal model:", TEMPORAL_MODEL_DIR)
        print("Temporal checkpoint:", TEMPORAL_CHECKPOINT)
        print("Temporal device:", self.device)

        checkpoint = torch.load(
            TEMPORAL_CHECKPOINT,
            map_location=self.device,
            weights_only=False
        )

        if "model_state" not in checkpoint:
            raise RuntimeError(
                "Task2 checkpoint does not contain 'model_state'. "
                f"Keys: {list(checkpoint.keys())}"
            )

        self.model = CNN_RNN()
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print(
            "Temporal checkpoint epoch:",
            checkpoint.get("epoch", "unknown")
        )
        print(
            "Temporal checkpoint accuracy:",
            checkpoint.get("acc", "unknown")
        )
        print("✅ Pretrained Temporal Replay Model READY")

    def reset(self):
        self.sequence.clear()
        self.total_frames = 0
        self.completed_windows = 0

        self.prediction = None
        self.certified = False
        self.confidence = 0.0
        self.probabilities = None

    def _prepare_face(self, face_crop):
        if face_crop is None or face_crop.size == 0:
            return None

        rgb = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB
        )

        return self.transform(rgb)

    def _run_window(self):
        if len(self.sequence) != self.sequence_length:
            return None

        input_tensor = torch.stack(
            list(self.sequence),
            dim=0
        ).unsqueeze(0).to(self.device)

        inference_start = time.perf_counter()

        with torch.no_grad():
            output = self.model(input_tensor)
            probs = torch.softmax(output, dim=1)[0]

        inference_ms = (
            time.perf_counter() - inference_start
        ) * 1000.0

        probabilities = probs.detach().cpu().numpy()

        self.completed_windows += 1

        print(
            "[TEMPORAL WINDOW] "
            f"#{self.completed_windows} | "
            f"REAL={probabilities[0]:.4f} | "
            f"PRINT={probabilities[1]:.4f} | "
            f"REPLAY={probabilities[2]:.4f} | "
            f"Inference={inference_ms:.2f} ms"
        )

        # Keep every completed window for probability fusion.
        if self.probabilities is None:
            self.probabilities = probabilities.astype(np.float32)
        else:
            self.probabilities = (
                self.probabilities + probabilities
            ) / 2.0

        real_p = float(self.probabilities[0])
        print_p = float(self.probabilities[1])
        replay_p = float(self.probabilities[2])

        print(
            "[TEMPORAL FUSED] "
            f"Windows={self.completed_windows} | "
            f"REAL={real_p:.4f} | "
            f"PRINT={print_p:.4f} | "
            f"REPLAY={replay_p:.4f}"
        )

        # -----------------------------------------------------
        # STRONG ATTACK: REJECT IMMEDIATELY
        # -----------------------------------------------------
        if replay_p >= 0.55 or (
            replay_p >= 0.35 and replay_p > real_p
        ):
            self.prediction = 2
            self.confidence = replay_p
            self.certified = True

            return False, (
                f"VIDEO / PHONE SCREEN REPLAY "
                f"({replay_p * 100:.1f}%)"
            )

        if print_p >= 0.65:
            self.prediction = 1
            self.confidence = print_p
            self.certified = True

            return False, (
                f"PHOTO / PRINT ATTACK "
                f"({print_p * 100:.1f}%)"
            )

        # -----------------------------------------------------
        # WINDOW #1: NOT FINAL
        # -----------------------------------------------------
        if self.completed_windows < self.required_windows:
            return None, (
                f"VERIFYING TEMPORAL SEQUENCE "
                f"(window 1/{self.required_windows}) | "
                f"REAL={real_p * 100:.1f}% | "
                f"REPLAY={replay_p * 100:.1f}%"
            )

        # -----------------------------------------------------
        # WINDOW #2: FINAL SECURITY DECISION
        # -----------------------------------------------------
        real_ok = real_p >= 0.70
        replay_ok = replay_p <= 0.25
        margin_ok = (real_p - replay_p) >= 0.20

        if real_ok and replay_ok and margin_ok:
            self.prediction = 0
            self.confidence = real_p
            self.certified = True

            return True, (
                f"REAL FACE "
                f"({real_p * 100:.1f}%)"
            )

        # Fail closed on ambiguity.
        self.prediction = (
            2 if replay_p >= real_p else 1
        )
        self.confidence = max(
            replay_p,
            print_p
        )
        self.certified = True

        return False, (
            f"REPLAY / SPOOF SUSPECTED | "
            f"REAL={real_p * 100:.1f}% | "
            f"PRINT={print_p * 100:.1f}% | "
            f"REPLAY={replay_p * 100:.1f}%"
        )

    def check(self, face_crop):
        if face_crop is None or face_crop.size == 0:
            return False, "INVALID FACE"

        # Only FINAL certified decisions short-circuit the detector.
        # Window #1 alone can never certify REAL.
        if self.certified:
            label = self.LABELS[self.prediction]

            if label == "REAL":
                return True, (
                    f"REAL FACE "
                    f"({self.confidence * 100:.1f}%)"
                )

            if label == "PRINT":
                return False, (
                    f"PHOTO / PRINT ATTACK "
                    f"({self.confidence * 100:.1f}%)"
                )

            return False, (
                f"VIDEO / PHONE SCREEN REPLAY "
                f"({self.confidence * 100:.1f}%)"
            )

        tensor = self._prepare_face(face_crop)

        if tensor is None:
            return False, "INVALID FACE"

        self.sequence.append(tensor)
        self.total_frames += 1

        # Need 11 frames for the first window.
        if self.total_frames < self.sequence_length:
            return None, (
                f"ANALYZING TEMPORAL SEQUENCE "
                f"({self.total_frames}/{self.sequence_length})"
            )

        # Window #1 at frame 11.
        if (
            self.completed_windows == 0
            and self.total_frames == self.sequence_length
        ):
            return self._run_window()

        # Window #2 at frame 16, using the latest 11 frames
        # (frames 6..16), which gives an overlapping temporal view.
        if (
            self.completed_windows == 1
            and self.total_frames >= self.second_window_after
        ):
            return self._run_window()

        # Between windows: keep analyzing. Do not say REAL.
        real_p = (
            float(self.probabilities[0])
            if self.probabilities is not None
            else 0.0
        )
        replay_p = (
            float(self.probabilities[2])
            if self.probabilities is not None
            else 0.0
        )

        return None, (
            f"VERIFYING TEMPORAL SEQUENCE "
            f"(window {self.completed_windows}/"
            f"{self.required_windows}) | "
            f"REAL={real_p * 100:.1f}% | "
            f"REPLAY={replay_p * 100:.1f}%"
        )


# ============================================================
# LOAD MODELS
# ============================================================

print("Loading Face Recognition...")

recognizer = FaceRecognizer()

print("Loading Liveness Detector...")

liveness = LivenessDetector()

print("Loading Blink Detector...")

blink = BlinkDetector()

print("Loading Depth Detector...")

depth_checker = DepthLiveness()

print("Loading Texture Detector...")

texture = TextureAnalysis()

print("Loading Pretrained Temporal Replay Detector...")
screen = VideoReplayDetector()

print("Loading Adaptive Authentication...")

adaptive = AdaptiveAuth()


# Serialize authentication requests to prevent state races.
auth_lock = threading.Lock()

print("Face Authentication Ready.")
print("[BUILD] AUTH_VIDEO_REPLAY_V9_FIXED_TWO_WINDOW")


# ============================================================
# DATABASE
# ============================================================

def connect_db():

    return sqlite3.connect("voters.db")


def init_db():

    conn = connect_db()

    sqlite3.register_adapter(
        np.ndarray,
        pickle.dumps
    )

    sqlite3.register_converter(
        "array",
        pickle.loads
    )

    cursor = conn.cursor()

    # --------------------------------------------------------
    # VOTERS
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS voters (

            name TEXT,

            email TEXT,

            phone TEXT,

            voter_id TEXT PRIMARY KEY,

            template BLOB,

            user_salt TEXT,

            has_voted INTEGER DEFAULT 0,

            registered INTEGER DEFAULT 0
        )
    """)

    # --------------------------------------------------------
    # CANDIDATES
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidates (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT,

            email TEXT,

            phone TEXT,

            voter_id TEXT UNIQUE,

            party TEXT,

            template BLOB,

            user_salt TEXT,

            status TEXT DEFAULT 'pending'
        )
    """)

    conn.commit()

    conn.close()


init_db()


# ============================================================
# UTILITY
# ============================================================

def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:

        return 0.0

    return np.dot(a, b) / denominator


# ============================================================
# FACE CONTRAST IMPROVEMENT
# ============================================================

def improve_face_contrast(face_crop):

    if face_crop is None or face_crop.size == 0:

        return face_crop

    lab = cv2.cvtColor(
        face_crop,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge(
        (l, a, b)
    )

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    return enhanced


# ============================================================
# LIVENESS LIGHTING NORMALIZATION
# ============================================================

def normalize_liveness_lighting(face_crop):

    if face_crop is None or face_crop.size == 0:

        return face_crop

    lab = cv2.cvtColor(
        face_crop,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    current_mean = np.mean(l)

    target_mean = 75.0

    if current_mean > 0:

        scale = target_mean / current_mean

        l = np.clip(
            l.astype(np.float32) * scale,
            0,
            255
        ).astype(np.uint8)

    lab = cv2.merge(
        (l, a, b)
    )

    normalized = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2BGR
    )

    return normalized


# ============================================================
# GET FACE CROP
# ============================================================
# MediaPipe tracks the face during authentication. This removes the
# 4-5 second InsightFace detector calls from the frame loop. InsightFace
# remains inside FaceRecognizer for the actual identity embedding.

def get_face_crop(frame, force=False):

    global face_cache
    global face_cache_crop

    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
    except Exception as e:
        print("Face tracking error:", e)
        return None, None

    if not result.multi_face_landmarks or len(result.multi_face_landmarks) != 1:
        face_cache = None
        face_cache_crop = None
        return None, None

    landmarks = result.multi_face_landmarks[0].landmark
    h, w = frame.shape[:2]
    xs = np.array([lm.x for lm in landmarks], dtype=np.float32)
    ys = np.array([lm.y for lm in landmarks], dtype=np.float32)

    x1 = int(np.clip(np.min(xs) * w, 0, w - 1))
    x2 = int(np.clip(np.max(xs) * w, 1, w))
    y1 = int(np.clip(np.min(ys) * h, 0, h - 1))
    y2 = int(np.clip(np.max(ys) * h, 1, h))

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(bw * 0.22)
    pad_y = int(bh * 0.28)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    if x2 <= x1 or y2 <= y1:
        return None, None

    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return None, None

    bbox = np.array([x1, y1, x2, y2], dtype=np.float32)
    face = SimpleNamespace(bbox=bbox, landmarks=landmarks)
    face_cache = face
    face_cache_crop = crop
    return face, crop


# ============================================================
# SUBMIT VOTE
# ============================================================

@app.route(
    "/submit_vote",
    methods=["POST"]
)
def submit_vote():

    try:

        data = request.get_json()

        candidate_voter_id = data.get(
            "candidate_voter_id"
        )

        voter_id = data.get(
            "voter_id"
        )

        conn = connect_db()

        cursor = conn.cursor()

        # ----------------------------------------------------
        # CHECK ALREADY VOTED
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT has_voted
            FROM voters
            WHERE voter_id=?
            """,
            (voter_id,)
        )

        row = cursor.fetchone()

        if row and row[0] == 1:

            conn.close()

            return jsonify({
                "success": False,
                "msg": "Already voted"
            })

        # ----------------------------------------------------
        # MARK VOTER AS VOTED
        # ----------------------------------------------------

        cursor.execute(
            """
            UPDATE voters
            SET has_voted=1
            WHERE voter_id=?
            """,
            (voter_id,)
        )

        # ----------------------------------------------------
        # INCREMENT CANDIDATE VOTE
        # ----------------------------------------------------

        cursor.execute(
            """
            UPDATE votes
            SET votes = votes + 1
            WHERE voter_id = ?
            """,
            (candidate_voter_id,)
        )

        conn.commit()

        conn.close()

        print("\nVOTE SUBMITTED")
        print(
            f"Voter ID: {voter_id}"
        )
        print(
            f"Candidate ID: {candidate_voter_id}"
        )
        print("====================\n")

        return jsonify({
            "success": True
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })


# ============================================================
# PROCESS FRAME
# ============================================================

@app.route(
    "/process_frame",
    methods=["POST"]
)
def process_frame():
    global screen_wall_time
    global auth_state
    global last_liveness_score
    global liveness_passed
    global screen_attack
    global quality_checked
    global screen_checked
    global screen_stage_start
    global screen_processing_total
    global screen_frame_count
    global blink_verified
    global auth_start
    global liveness_score_added
    global blink_score_added
    global quality_score_added
    global screen_score_added
    global liveness_stage_start, liveness_wall_time, liveness_inference_total, liveness_inference_count
    global blink_stage_start, blink_wall_time, blink_processing_total, blink_processing_count
    global collect_start, collect_wall_time, verify_start, verify_wall_time

    # Prevent two browser requests from changing authentication state
    # at the same time.
    with auth_lock:

        # ========================================================
        # SCREEN ATTACK ALREADY DETECTED
        # ========================================================

        if screen_attack:
            return jsonify({
                "status": "PHONE SCREEN DETECTED",
                "verified": False,
                "restart": False
            })

        # ========================================================
        # RECEIVE IMAGE
        # ========================================================

        try:
            data = request.get_json()
            image_data = data["image"]

            if "," in image_data:
                image_data = image_data.split(",", 1)[1]

            image_bytes = base64.b64decode(image_data)

            image_array = np.frombuffer(
                image_bytes,
                np.uint8
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

        except Exception as e:
            print("Frame decoding error:", e)

            return jsonify({
                "status": "INVALID FRAME",
                "verified": False
            })

        if frame is None:
            return jsonify({
                "status": "INVALID FRAME",
                "verified": False
            })

        # Start total authentication timer on the first valid frame.
        if auth_start == 0:
            auth_start = time.perf_counter()

        # ========================================================
        # FACE DETECTION
        # ========================================================

        face, face_crop = get_face_crop(frame)

        if face is None or face_crop is None:
            return jsonify({
                "status": "SHOW ONE FACE",
                "verified": False
            })

        bbox = face.bbox.astype(int)

        # ========================================================
        # FACE QUALITY - ONCE
        # ========================================================

        if not quality_checked:

            t_quality = time.perf_counter()

            quality_face = improve_face_contrast(face_crop)

            good, message = FaceQuality.is_good_face(
                quality_face,
                frame,
                bbox
            )

            quality_time = time.perf_counter() - t_quality

            face_gray = cv2.cvtColor(
                face_crop,
                cv2.COLOR_BGR2GRAY
            )

            face_mean = np.mean(face_gray)
            face_contrast = np.std(face_gray)

            print(
                f"[QUALITY] "
                f"Result={good} | "
                f"Message={message} | "
                f"Mean={face_mean:.1f} | "
                f"Contrast={face_contrast:.1f} | "
                f"Time={quality_time * 1000:.2f} ms"
            )

            if not good and message != "LOW CONTRAST":
                return jsonify({
                    "status": message,
                    "verified": False
                })

            if not good and message == "LOW CONTRAST":
                print(
                    "LOW CONTRAST -> using enhanced face"
                )

            quality_checked = True

        # ========================================================
        # PRIMARY AUTH STATE GATE
        # Run screen, liveness and blink checks until all pass.
        # No randomized replay challenge is used.
        # ========================================================
        if auth_state in ("LIVENESS", "PARALLEL"):

            # ========================================================
            # SCREEN CHECK
            # ========================================================
            if not screen_checked:

                if screen_stage_start is None:
                    screen_stage_start = time.perf_counter()
                    screen_processing_total = 0.0
                    screen_frame_count = 0

                    print("\n========================================")
                    print(">>> TEMPORAL REPLAY ANALYSIS STARTED")
                    print(">>> LIVENESS + BLINK RUNNING IN PARALLEL")
                    print("========================================")

                screen_process_start = time.perf_counter()
                screen_ok, screen_msg = screen.check(face_crop)

                screen_process_time = time.perf_counter() - screen_process_start
                screen_processing_total += screen_process_time
                screen_frame_count += 1

                print(
                    f"[SCREEN FRAME {screen_frame_count:03d}] "
                    f"Processing: {screen_process_time * 1000:.2f} ms | "
                    f"Status: {screen_msg}"
                )

                if screen_ok is False:
                    screen_total_time = time.perf_counter() - screen_stage_start
                    screen_wall_time = screen_total_time
                    print("\n========================================")
                    print("       SCREEN TIMING")
                    print("========================================")
                    print("Result             : PHONE SCREEN DETECTED")
                    print(f"Stage Time         : {screen_total_time:.3f} sec")
                    print(f"Frames Analyzed    : {screen_frame_count}")
                    print(f"Processing Time    : {screen_processing_total * 1000:.2f} ms")
                    print("========================================")
                    screen_attack = True
                    return jsonify({"status": screen_msg, "verified": False})

                if screen_ok is True:
                    screen_checked = True
                    screen_total_time = time.perf_counter() - screen_stage_start
                    screen_wall_time = screen_total_time
                    average_processing = screen_processing_total / max(screen_frame_count, 1)
                    print("\n========================================")
                    print("       SCREEN TIMING")
                    print("========================================")
                    print("Result             : REAL FACE")
                    print(f"Stage Time         : {screen_total_time:.3f} sec")
                    print(f"Frames Analyzed    : {screen_frame_count}")
                    print(f"Processing Time    : {screen_processing_total * 1000:.2f} ms")
                    print(f"Average Processing : {average_processing * 1000:.2f} ms/frame")
                    print("========================================")

            # ========================================================
            # LIVENESS - RUN UNTIL PASSED
            # ========================================================
            if not liveness_passed:
                if liveness_stage_start is None:
                    liveness_stage_start = time.perf_counter()

                face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                before_brightness = np.mean(face_gray)
                liveness_face = normalize_liveness_lighting(face_crop)
                live_gray = cv2.cvtColor(liveness_face, cv2.COLOR_BGR2GRAY)
                after_brightness = np.mean(live_gray)

                print(
                    f"FACE LIGHTING -> Before: {before_brightness:.1f} | "
                    f"After: {after_brightness:.1f}"
                )

                liveness_process_start = time.perf_counter()
                live, score = liveness.check(liveness_face)
                liveness_process_time = time.perf_counter() - liveness_process_start
                liveness_inference_total += liveness_process_time
                liveness_inference_count += 1
                last_liveness_score = score

                print(
                    f"[LIVENESS] Score={score:.6f} | Result={live} | "
                    f"Time={liveness_process_time * 1000:.2f} ms"
                )

                if live is False:
                    print(">>> SPOOF DETECTED")
                    reset_auth()
                    return jsonify({"status": "SPOOF DETECTED", "verified": False})

                if live is True:
                    liveness_passed = True
                    liveness_wall_time = time.perf_counter() - liveness_stage_start
                    if not liveness_score_added:
                        adaptive.add(True, 30, "Liveness")
                        liveness_score_added = True
                    print(">>> LIVENESS VERIFIED")

            # ========================================================
            # BLINK - CONTINUOUS CHECK
            # ========================================================
            if blink_stage_start is None:
                blink_stage_start = time.perf_counter()

            blink_process_start = time.perf_counter()
            passed, blink_message = blink.check(face_crop, landmarks=getattr(face, "landmarks", None), frame_shape=frame.shape)
            blink_process_time = time.perf_counter() - blink_process_start
            blink_processing_total += blink_process_time
            blink_processing_count += 1

            if passed:
                blink_verified = True
                blink_wall_time = time.perf_counter() - blink_stage_start

            print(
                f"[BLINK] Result={passed} | Status={blink_message} | "
                f"Time={blink_process_time * 1000:.2f} ms"
            )

            # ========================================================
            # STATUS
            # ========================================================
            if not (liveness_passed and blink_verified and screen_checked):
                live_status = "LIVENESS VERIFIED" if liveness_passed else "LIVENESS CHECKING"
                blink_status = "BLINK VERIFIED" if blink_verified else (
                    "BLINK: PLEASE BLINK" if blink_message == "PLEASE BLINK"
                    else "BLINK: " + blink_message
                )
                screen_status = "TEMPORAL VERIFIED" if screen_checked else "TEMPORAL CHECKING"

                print(
                    f">>> PARALLEL STATUS | {live_status} | "
                    f"{blink_status} | {screen_status}"
                )

                return jsonify({
                    "status": f"{screen_status} | {live_status} | {blink_status}",
                    "verified": False
                })

            # ========================================================
            # ALL PRIMARY CHECKS PASSED - DIRECTLY TO COLLECT
            # ========================================================
            print("\n>>> LIVENESS + BLINK + SCREEN VERIFIED")

            if not quality_score_added:
                adaptive.add(True, 10, "Face Quality")
                quality_score_added = True

            if not screen_score_added:
                adaptive.add(True, 10, "Temporal Replay")
                screen_score_added = True

            if not blink_score_added:
                adaptive.add(True, 30, "Blink")
                blink_score_added = True

            print("\n========== TRUST SCORE ==========")
            print("Liveness        : +30")
            print("Blink           : +30")
            print("Face Quality    : +10")
            print("Temporal Replay : +10")
            print(f"TOTAL TRUST SCORE: {adaptive.score}")
            print("=================================")

            # ========================================================
            # SECOND SECURITY CHECK
            # ========================================================
            texture_ok, texture_msg = texture.check(face_crop)
            depth_ok, depth_msg = depth_checker.check(frame, landmarks=getattr(face, "landmarks", None))

            if not texture_ok:
                print("Texture Failed:", texture_msg)
            if not depth_ok:
                print("Depth Failed:", depth_msg)

            suspicious = 0
            if not texture_ok:
                suspicious += 1
            if not depth_ok:
                suspicious += 1
            if screen_attack:
                suspicious += 1

            if suspicious >= 2:
                reset_auth()
                return jsonify({"status": "REPLAY / SPOOF DETECTED", "verified": False})

            # No randomized challenge: proceed directly to face collection.
            auth_state = "COLLECT"

            return jsonify({
                "status": "LIVE | BLINK VERIFIED | COLLECTING FACE",
                "verified": False
            })

        # ========================================================
    # COLLECT
    #
    # IMPORTANT:
    # INSIGHTFACE EMBEDDING IS CALCULATED ONLY HERE.
    # ========================================================

    if auth_state == "COLLECT":

        global collect_start, collect_wall_time
        if collect_start is None:
            collect_start = time.perf_counter()

        embedding, detected_face = recognizer.get_embedding(
            frame
        )

        if embedding is None:

            return jsonify({
                "status": "FACE NOT DETECTED",
                "verified": False
            })

        count = collect_embedding(
            embedding,
            embeddings
        )

        if count < GOOD_FRAMES_REQUIRED:

            return jsonify({
                "status":
                    f"Collecting "
                    f"{count}/"
                    f"{GOOD_FRAMES_REQUIRED}",
                "verified": False
            })

        auth_state = "VERIFY"

        return jsonify({
            "status": "VERIFYING...",
            "verified": False
        })

    # ========================================================
    # VERIFY
    # ========================================================

    if auth_state == "VERIFY":

        global verify_start, verify_wall_time
        if verify_start is None:
            verify_start = time.perf_counter()

        if len(embeddings) == 0:

            reset_auth()

            return jsonify({
                "status": "NO FACE EMBEDDING",
                "verified": False
            })

        avg_embedding = np.mean(
            np.array(embeddings),
            axis=0
        )

        avg_embedding = avg_embedding.astype(
            np.float32
        )

        norm = np.linalg.norm(
            avg_embedding
        )

        if norm == 0:

            reset_auth()

            return jsonify({
                "status": "INVALID EMBEDDING",
                "verified": False
            })

        avg_embedding /= norm

        print(
            "Final Score:",
            adaptive.score
        )

        print("VERIFY")

        decision = adaptive.decision(
            last_liveness_score
        )

        print(
            "Adaptive Score :",
            adaptive.score
        )

        print(
            "MiniFASNet Score :",
            last_liveness_score
        )

        if adaptive.score < 80:

            reset_auth()

            return jsonify({
                "status": "LOW TRUST SCORE",
                "verified": False
            })

        if decision == "REJECT":

            reset_auth()

            return jsonify({
                "status": "AUTHENTICATION FAILED",
                "verified": False
            })

        result = secure_verify(
            avg_embedding,
            connect_db
        )

        print(
            "Result from TEE:",
            result
        )

        if result["success"]:

            verify_wall_time = time.perf_counter() - verify_start if verify_start is not None else 0.0
            collect_wall_time = (time.perf_counter() - collect_start) if collect_start is not None else 0.0
            total = time.perf_counter() - auth_start if auth_start else 0.0

            liveness_infer_avg = (
                liveness_inference_total / liveness_inference_count
                if liveness_inference_count else 0.0
            )
            blink_avg = (
                blink_processing_total / blink_processing_count
                if blink_processing_count else 0.0
            )
            screen_avg = (
                screen_processing_total / screen_frame_count
                if screen_frame_count else 0.0
            )

            print("\n========== TIMING SUMMARY ==========")
            print(f"SCREEN (wall)       : {screen_wall_time:.2f} sec")
            print(f"SCREEN processing   : {screen_processing_total * 1000:.2f} ms")
            print(f"SCREEN avg/frame    : {screen_avg * 1000:.2f} ms")
            print(f"SCREEN frames       : {screen_frame_count}")
            print(f"LIVENESS (wall)     : {liveness_wall_time:.2f} sec")
            print(f"LIVENESS inference  : {liveness_inference_total * 1000:.2f} ms")
            print(f"LIVENESS avg/call   : {liveness_infer_avg * 1000:.2f} ms")
            print(f"BLINK (wall)        : {blink_wall_time:.2f} sec")
            print(f"BLINK processing    : {blink_processing_total * 1000:.2f} ms")
            print(f"BLINK avg/call      : {blink_avg * 1000:.2f} ms")
            print(f"COLLECT             : {collect_wall_time:.2f} sec")
            print(f"VERIFY              : {verify_wall_time:.2f} sec")
            print("------------------------------------")
            print(f"TOTAL               : {total:.2f} sec")
            print("NOTE                : Parallel stage wall times are NOT added to TOTAL.")
            print("====================================")

            voter_name = result.get(
                "name",
                ""
            )

            voter_id = result.get(
                "voter_id",
                ""
            )

            score = result.get(
                "score",
                0.0
            )

            reset_auth()

            return jsonify({
                "status": "VERIFIED",
                "verified": True,
                "name": voter_name,
                "voter_id": voter_id,
                "score": score
            })

        reset_auth()

        return jsonify({
            "status": "FACE NOT MATCHED",
            "verified": False
        })

    # ========================================================
    # FALLBACK
    # ========================================================

    return jsonify({
        "status": "PROCESSING",
        "verified": False
    })


# ============================================================
# RESET AUTHENTICATION API
# ============================================================

@app.route(
    "/reset_auth",
    methods=["POST"]
)
def reset_auth_api():

    reset_auth()

    return jsonify({
        "success": True
    })


@app.route(
    "/reset",
    methods=["POST"]
)
def reset_route():

    reset_auth()

    return jsonify({
        "success": True
    })


# ============================================================
# RESET AUTHENTICATION
# ============================================================

def reset_auth():

    global auth_state, blink_verified, screen_attack
    global quality_checked, screen_checked, last_liveness_score, liveness_passed
    global auth_start
    global screen_stage_start, screen_wall_time, screen_processing_total, screen_frame_count
    global liveness_stage_start, liveness_wall_time, liveness_inference_total, liveness_inference_count
    global blink_stage_start, blink_wall_time, blink_processing_total, blink_processing_count
    global collect_start, collect_wall_time, verify_start, verify_wall_time
    global liveness_score_added, blink_score_added, quality_score_added, screen_score_added
    global face_cache, face_cache_crop

    auth_state = "LIVENESS"
    blink_verified = False
    screen_attack = False
    quality_checked = False
    screen_checked = False
    liveness_passed = False

    liveness_score_added = False
    blink_score_added = False
    quality_score_added = False
    screen_score_added = False

    last_liveness_score = None
    auth_start = 0.0

    screen_stage_start = None
    screen_wall_time = 0.0
    screen_processing_total = 0.0
    screen_frame_count = 0

    liveness_stage_start = None
    liveness_wall_time = 0.0
    liveness_inference_total = 0.0
    liveness_inference_count = 0

    blink_stage_start = None
    blink_wall_time = 0.0
    blink_processing_total = 0.0
    blink_processing_count = 0

    collect_start = None
    collect_wall_time = 0.0
    verify_start = None
    verify_wall_time = 0.0

    embeddings.clear()
    face_cache = None
    face_cache_crop = None

    liveness.reset()
    blink.reset()
    adaptive.reset()
    screen.reset()


# ============================================================
# VOTE STATUS
# ============================================================

@app.route(
    "/check_vote_status",
    methods=["POST"]
)
def check_vote_status():

    try:

        data = request.get_json()

        voter_id = data.get(
            "voter_id"
        )

        if not voter_id:

            return jsonify({
                "success": False,
                "already_voted": False,
                "msg":
                    "Voter ID missing"
            })

        conn = connect_db()

        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT has_voted
            FROM voters
            WHERE voter_id = ?
            """,
            (voter_id,)
        )

        voter = cursor.fetchone()

        conn.close()

        if voter is None:

            return jsonify({
                "success": False,
                "already_voted": False,
                "msg":
                    "Voter not found"
            })

        return jsonify({
            "success": True,
            "already_voted":
                voter[0] == 1
        })

    except Exception as e:

        print(
            "Vote status check error:",
            e
        )

        return jsonify({
            "success": False,
            "already_voted": False,
            "msg": str(e)
        })


# ============================================================
# COLLECT EMBEDDING
# ============================================================

def collect_embedding(
    embedding,
    embeddings
):

    global last_capture

    now = time.time()

    if len(embeddings) == 0:

        embeddings.append(
            embedding
        )

        last_capture = now

        return len(embeddings)

    if now - last_capture > 0.2:

        embeddings.append(
            embedding
        )

        last_capture = now

    return len(embeddings)


# ============================================================
# SESSION KEY
# ============================================================

def generate_session_key(
    device_key,
    user_salt
):

    nonce = secrets.token_bytes(
        32
    )

    message = (
        user_salt.encode()
        + nonce
    )

    session_key = hmac.new(
        device_key.encode(),
        message,
        hashlib.sha256
    ).digest()

    return session_key, nonce


# ============================================================
# SESSION SEED
# ============================================================

def session_seed(session_key):

    return int.from_bytes(
        session_key[:8],
        "big"
    )


# ============================================================
# TRANSFORM EMBEDDING
# ============================================================

def transform_embedding(
    embedding,
    session_key
):

    seed = session_seed(
        session_key
    )

    rng = np.random.default_rng(
        seed
    )

    n = len(embedding)

    R = rng.normal(
        0,
        1,
        (n, n)
    ).astype(
        np.float32
    )

    Q, _ = np.linalg.qr(R)

    transformed = (
        Q @ embedding
    )

    norm = np.linalg.norm(
        transformed
    )

    if norm != 0:

        transformed /= norm

    return transformed.astype(
        np.float32
    )


# ============================================================
# VERIFY EMBEDDING
# ============================================================

def verify_embedding(
    embedding
):

    embedding = (
        embedding.astype(
            np.float32
        )
    )

    norm = np.linalg.norm(
        embedding
    )

    if norm == 0:

        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    embedding /= norm

    DEVICE_KEY = (
        "EDGE_DEVICE_SECRET"
    )

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            voter_id,
            name,
            template,
            user_salt
        FROM voters
        WHERE registered = 1
        """
    )

    users = cursor.fetchall()

    conn.close()

    if not users:

        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    best_score = -1.0

    best_match = None

    for (
        voter_id,
        name,
        db_blob,
        user_salt
    ) in users:

        # ----------------------------------------------------
        # SESSION KEY
        # ----------------------------------------------------

        session_key, nonce = (
            generate_session_key(
                DEVICE_KEY,
                user_salt
            )
        )

        print(
            "Session nonce generated"
        )

        # ----------------------------------------------------
        # CANCELABLE TEMPLATE
        # ----------------------------------------------------

        query_template = (
            create_cancelable_template(
                embedding,
                DEVICE_KEY,
                user_salt
            ).astype(
                np.float32
            )
        )

        norm = np.linalg.norm(
            query_template
        )

        if norm != 0:

            query_template /= norm

        # ----------------------------------------------------
        # STORED TEMPLATE
        # ----------------------------------------------------

        stored_template = (
            pickle.loads(
                db_blob
            ).astype(
                np.float32
            )
        )

        stored_norm = np.linalg.norm(
            stored_template
        )

        if stored_norm != 0:

            stored_template /= (
                stored_norm
            )

        # ----------------------------------------------------
        # MATCH
        # ----------------------------------------------------

        score = cosine_similarity(
            query_template,
            stored_template
        )

        print(
            f"{name:20} "
            f"Score = {score:.4f}"
        )

        if score > best_score:

            best_score = score

            best_match = {
                "voter_id": voter_id,
                "name": name
            }

    # ========================================================
    # DECISION
    # ========================================================

    THRESHOLD = 0.72

    if (
        best_match is None
        or best_score < THRESHOLD
    ):

        print(
            "Verification Failed"
        )

        print(
            "Best Score:",
            best_score
        )

        return {
            "success": False,
            "score":
                float(best_score),
            "name": "",
            "voter_id": ""
        }

    print(
        "\n========== SESSION "
        "BIOMETRIC MATCH =========="
    )

    print(
        "Session Key : GENERATED"
    )

    print(
        "Matched User :",
        best_match["name"]
    )

    print(
        "Voter ID :",
        best_match["voter_id"]
    )

    print(
        "Score :",
        best_score
    )

    print(
        "============================================="
    )

    return {
        "success": True,
        "score":
            float(best_score),
        "name":
            best_match["name"],
        "voter_id":
            best_match["voter_id"]
    }


# ============================================================
# GET CANDIDATES
# ============================================================

@app.route(
    "/get_candidates",
    methods=["GET"]
)
def get_candidates():

    conn = connect_db()

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            voter_id,
            name,
            party
        FROM candidates
        WHERE status='approved'
        """
    )

    rows = cursor.fetchall()

    conn.close()

    candidates = []

    for row in rows:

        candidates.append({
            "voter_id":
                row["voter_id"],
            "name":
                row["name"],
            "party":
                row["party"]
        })

    return jsonify(
        candidates
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    import logging

    log = logging.getLogger(
        "werkzeug"
    )

    log.setLevel(
        logging.ERROR
    )

    print(
        "\n===================================="
    )

    print(
        "VOTING BACKEND RUNNING"
    )

    print(
        "===================================="
    )

    print(
        "Authentication API:"
    )

    print(
        "http://127.0.0.1:5000/process_frame"
    )

    print(
        "------------------------------------"
    )

    print(
        "Vote API:"
    )

    print(
        "http://127.0.0.1:5000/submit_vote"
    )

    print(
        "===================================="
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )