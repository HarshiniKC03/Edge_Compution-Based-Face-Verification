import warnings
warnings.filterwarnings("ignore")
import os
import sys
import cv2
import numpy as np
import sqlite3
import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
from cancelable_transform import create_cancelable_template
import hashlib
import json
from collections import deque
import mediapipe as mp
from tee.secure_engine import secure_verify


mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
auth_state = "CHALLENGE"
GOOD_FRAMES_REQUIRED = 3
embeddings = deque(maxlen=GOOD_FRAMES_REQUIRED)
challenge_stage_done = False
screen_attack = False

FACE_DIR = r"C:\Users\harsh\OneDrive\Desktop\PROJECT\Silent-Face-Anti-Spoofing-master"
liveness_passed = False
if FACE_DIR not in sys.path:
    sys.path.append(FACE_DIR)
from recognition import FaceRecognizer
from auth.quality import FaceQuality
from auth.liveness import LivenessDetector
from auth.head_pose import HeadPose
head_pose = HeadPose()
from auth.blink import BlinkDetector
blink = BlinkDetector()
from auth.eye_gaze import EyeGazeDetector
eye_gaze = EyeGazeDetector()
from auth.mouth_motion import MouthMotionDetector
mouth = MouthMotionDetector()
from auth.challenge import ChallengeManager
challenge = ChallengeManager()
from auth.depth_liveness import DepthLiveness
depth_checker = DepthLiveness()
from auth.replay_detector import ReplayDetector
from auth.texture_analysis import TextureAnalysis
from adaptive_auth import AdaptiveAuth
replay = ReplayDetector()
texture = TextureAnalysis()
adaptive = AdaptiveAuth()
from auth.screen_flicker import ScreenFlickerDetector
screen = ScreenFlickerDetector()
sys.path.append(
    r"C:\Users\harsh\OneDrive\Desktop\PROJECT\Silent-Face-Anti-Spoofing-master"
)
from insightface.app import FaceAnalysis
print("Loading InsightFace...")
model = FaceAnalysis(
    name="buffalo_l",
    providers=['CPUExecutionProvider']
)
model.prepare(
    ctx_id=0,
    det_size=(640, 640)
)
print("Loading Face Recognition...")
recognizer = FaceRecognizer()
print("Loading Liveness Detector...")
liveness = LivenessDetector()
print("Face Authentication Ready.")

# ================= APP =================
app = Flask(__name__)
CORS(app)

# ================= DB =================
def connect_db():
    return sqlite3.connect("voters.db")

def init_db():

    conn = connect_db()
    sqlite3.register_adapter(np.ndarray, pickle.dumps)
    sqlite3.register_converter("array", pickle.loads)
    cursor = conn.cursor()

    # voters table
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

    # candidates table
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
# ================= UTILS =================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ================= SUBMIT VOTE =================
@app.route("/submit_vote", methods=["POST"])
def submit_vote():

    try:

        data = request.json

        candidate = data.get("candidate")

        voter_id = data.get("voter_id")

        conn = connect_db()

        cursor = conn.cursor()

        # check already voted
        cursor.execute(
            "SELECT has_voted FROM voters WHERE voter_id=?",
            (voter_id,)
        )

        row = cursor.fetchone()

        if row and row[0] == 1:

            conn.close()

            return jsonify({
                "success": False,
                "msg": "Already voted"
            })

      
        cursor.execute(
            """
            UPDATE voters
            SET has_voted=1
            WHERE voter_id=?
            """,
            (voter_id,)
        )

        conn.commit()

        conn.close()

        print("\n✅ VOTE SUBMITTED")
        print(f"Voter ID: {voter_id}")
        print(f"Candidate: {candidate}")
        print("====================\n")

        return jsonify({
            "success": True
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })

@app.route("/process_frame", methods=["POST"])
def process_frame():
   
   global screen_attack
   if screen_attack:
    return jsonify({
        "status": "RESTART VERIFICATION",
        "verified": False
    })
   data = request.get_json()
   image = data["image"].split(",")[1]
   image = base64.b64decode(image)
   image = np.frombuffer(image, np.uint8)
   frame = cv2.imdecode(image, cv2.IMREAD_COLOR)
   embedding, face = recognizer.get_embedding(frame)
   if embedding is None or face is None:
    return jsonify({
        "status": "SHOW ONE FACE",
        "verified": False
    })
   bbox = face.bbox.astype(int)
   x1, y1, x2, y2 = bbox
   face_crop = frame[y1:y2, x1:x2]
   if face_crop.size == 0:
    return jsonify({
        "status": "NO FACE",
        "verified": False
    })
   global auth_state
   global challenge_stage_done
   # ================= CHALLENGE STAGE =================
   if auth_state == "CHALLENGE":
     if challenge.get() is None:
        adaptive.reset()
        replay.reset()
        screen.reset()
        challenge_stage_done = False
        challenge.new()

    # ---------- Face Quality ----------
     good, message = FaceQuality.is_good_face(face_crop, frame, bbox)
     if not good:
        challenge_stage_done = False
        return jsonify({
            "status": message,
            "verified": False
        })

    # ---------- Texture ----------
     texture_ok, texture_msg = texture.check(face_crop)
     if not texture_ok:
        challenge_stage_done = False
        return jsonify({
            "status": texture_msg,
            "verified": False
        })
    # ---------- Screen Flicker ----------
     screen_ok, screen_msg = screen.check(face_crop)
     if screen_ok is None:
        return jsonify({
            "status": screen_msg,
            "verified": False
        })
     if not screen_ok:
       screen_attack = True
       return jsonify({
        "status": "PHONE SCREEN DETECTED",
        "verified": False
    })
    # ---------- Replay ----------
     replay_ok, replay_msg = replay.check(frame)
     if not replay_ok:
        challenge_stage_done = False
        return jsonify({
            "status": replay_msg,
            "verified": False
        })
    # ---------- Depth ----------
     depth_ok, depth_msg = depth_checker.check(frame)
     if not depth_ok:
        challenge_stage_done = False
        return jsonify({
            "status": depth_msg,
            "verified": False
        })
    # ===================================================
    # ADD SCORE ONLY ONCE
    # ===================================================
     if not challenge_stage_done:
        adaptive.add(True, 10)
        print("Score after Quality:", adaptive.score)
        adaptive.add(True, 15)
        print("Score after Texture:", adaptive.score)
        adaptive.add(True, 15)
        print("Score after Screen:", adaptive.score)
        adaptive.add(True, 10)
        print("Score after Replay:", adaptive.score)
        challenge_stage_done = True
    # ---------- Move to Random Challenge ----------
     auth_state = challenge.get()

     instruction = {
        "HEAD": "TURN YOUR HEAD LEFT OR RIGHT",
        "BLINK": "PLEASE BLINK",
        "EYE_GAZE": "EYE: LOOK LEFT OR RIGHT",
        "MOUTH": "OPEN YOUR MOUTH"
    }

     return jsonify({
        "status": instruction[auth_state],
        "verified": False
    })
# ---------------- HEAD POSE ----------------
   if auth_state == "HEAD":
    passed, message = head_pose.check(frame)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    if passed:
     adaptive.add(True, 20)
     print("Score after Challenge:", adaptive.score)
     
    auth_state = "LIVENESS"
    return jsonify({
        "status": "HEAD POSE OK",
        "verified": False
    })
# ---------------- BLINK ----------------
   if auth_state == "BLINK":
    passed, message = blink.check(frame)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    if passed:
     adaptive.add(True, 20)
     print("Score after Challenge:", adaptive.score)
    auth_state = "LIVENESS"
    return jsonify({
        "status": "BLINK OK",
        "verified": False
    })
# ---------------- EYE GAZE ----------------
   if auth_state == "EYE_GAZE":
    passed, message = eye_gaze.check(frame)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    if passed:
     adaptive.add(True, 20)
     print("Score after Challenge:", adaptive.score)
    auth_state = "LIVENESS"
    return jsonify({
        "status": "EYE GAZE OK",
        "verified": False
    })
# ---------------- MOUTH ----------------
   if auth_state == "MOUTH":
    passed, message = mouth.check(frame)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    if passed:
     adaptive.add(True, 20)
     print("Score after Challenge:", adaptive.score)
    auth_state = "LIVENESS"
    return jsonify({
        "status": "MOUTH OK",
        "verified": False
    })
# ---------------- MINIFASNET ----------------
   if auth_state == "LIVENESS":
    live, score = liveness.check(face_crop)
    if live is None:
        return jsonify({
            "status": f"Liveness {liveness.real_frames}/3",
            "verified": False
        })
    if live is False:
        reset_auth()
        embeddings.clear()
        return jsonify({
            "status": "SPOOF DETECTED",
            "verified": False
        })
    adaptive.add(True, 30)
    print("Score after Liveness:", adaptive.score)
    auth_state = "COLLECT"
    return jsonify({
        "status": "LIVENESS PASSED",
        "verified": False
    })
   if auth_state == "COLLECT":
    count = collect_embedding(
        embedding,
        embeddings
    )
    if count < GOOD_FRAMES_REQUIRED:

        return jsonify({
            "status": f"Collecting {count}/{GOOD_FRAMES_REQUIRED}",
            "verified": False
        })

    auth_state = "VERIFY"
   if auth_state == "VERIFY":
     avg_embedding = np.mean(
        np.array(embeddings),
        axis=0
    )
     decision = adaptive.decision()
     if decision == "REJECT":
      reset_auth()
      return jsonify({
        "status": "AUTHENTICATION FAILED",
        "verified": False
     })

     elif decision == "EXTRA_CHALLENGE":
      challenge.reset()
      auth_state = "CHALLENGE"

      return jsonify({
        "status": "ADDITIONAL VERIFICATION REQUIRED",
        "verified": False
     })
     avg_embedding = avg_embedding.astype(np.float32)
     avg_embedding /= np.linalg.norm(avg_embedding)
     result = secure_verify(
     avg_embedding,
     connect_db
    )
     print("Result from TEE:", result)
     embeddings.clear()
     reset_auth()
     
     if result["success"]:
        
        return jsonify({
            "status": "VERIFIED",
            "verified": True,
            "name": result["name"],
            "voter_id": result["voter_id"],
            "score": result["score"]
        })
     return jsonify({
        "status": "FACE NOT MATCHED",
        "verified": False
    })

@app.route("/reset_auth", methods=["POST"])
def reset_auth_api():
    global screen_attack

    screen_attack = False
    reset_auth()

    return jsonify({
        "success": True
    })
def reset_auth():
    global auth_state
    global challenge_stage_done
    global screen_attack

    auth_state = "CHALLENGE"
    challenge_stage_done = False
    screen_attack = False

    embeddings.clear()
    challenge.reset()
    liveness.reset()
    blink.reset()
    eye_gaze.reset()
    mouth.reset()
    head_pose.reset()
    adaptive.reset()
    replay.reset()
    screen.reset()


def collect_embedding(
        embedding,
        embeddings,
        threshold=0.958
):

    if len(embeddings) == 0:
        embeddings.append(embedding)
        return len(embeddings)

    similarity = np.dot(
        embedding,
        embeddings[-1]
    ) / (
        np.linalg.norm(embedding) *
        np.linalg.norm(embeddings[-1])
    )

    if similarity < threshold:
        embeddings.append(embedding)

    return len(embeddings)
def verify_embedding(embedding):

    # ---------- Step 1 : Normalize ----------
    embedding = embedding.astype(np.float32)
    embedding /= np.linalg.norm(embedding)

    DEVICE_KEY = "EDGE_DEVICE_SECRET"

    # ---------- Step 2 : Read Registered Users ----------
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT voter_id,
               name,
               template,
               user_salt
        FROM voters
        WHERE registered = 1
    """)

    users = cursor.fetchall()
    conn.close()

    if len(users) == 0:
        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    best_score = -1.0
    best_match = None

    # ---------- Step 3 : Compare with Every User ----------
    for voter_id, name, db_blob, user_salt in users:

        # Stored Cancelable Template
        stored_template = pickle.loads(db_blob).astype(np.float32)

        # ---------- Cancelable Biometrics ----------
        query_template = create_cancelable_template(
            embedding,
            DEVICE_KEY,
            user_salt
        ).astype(np.float32)

        # Normalize templates
        query_template /= np.linalg.norm(query_template)
        stored_template /= np.linalg.norm(stored_template)

        # Template Matching
        score = cosine_similarity(
            query_template,
            stored_template
        )

        print(f"{name:20}  Score = {score:.4f}")

        if score > best_score:
            best_score = score
            best_match = {
                "voter_id": voter_id,
                "name": name
            }

    # ---------- Step 4 : Decision ----------
    THRESHOLD = 0.72

    if best_match is None or best_score < THRESHOLD:

        print("Verification Failed")
        print("Best Score :", best_score)

        return {
            "success": False,
            "score": float(best_score),
            "name": "",
            "voter_id": ""
        }

    print("\n========== CANCELABLE BIOMETRIC MATCH ==========")
    print("Matched User :", best_match["name"])
    print("Voter ID     :", best_match["voter_id"])
    print("Score        :", best_score)
    print("===============================================\n")

    return {
        "success": True,
        "score": float(best_score),
        "name": best_match["name"],
        "voter_id": best_match["voter_id"]
    }

@app.route("/get_candidates", methods=["GET"])
def get_candidates():

    conn = connect_db()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            name,
            email,
            phone,
            voter_id,
            party,
            status
        FROM candidates
    """)

    rows = cursor.fetchall()
    conn.close()

    candidates = []

    for row in rows:
        candidates.append({
            "voter_id": row["voter_id"],
            "name": row["name"],
            "email": row["email"],
            "phone": row["phone"],
            "party": row["party"],
            "status": row["status"]
        })

    return jsonify(candidates)
# ================= RUN =================
if __name__ == "__main__":

    import logging

    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    print("\n====================================")
    print("VOTING BACKEND RUNNING")
    print("====================================")
    print("Authentication API:")
    print("http://127.0.0.1:5000/process_frame")
    print("------------------------------------")
    print("Vote API:")
    print("http://127.0.0.1:5000/submit_vote")
    print("====================================")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )