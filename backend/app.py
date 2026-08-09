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
from security.tee.secure_engine import secure_verify
import time
import hmac
import secrets

global current_stage
global stage_start
stage_start = time.perf_counter()
stage_times = {}
auth_start = 0
def enter_stage(stage):
    global current_stage, stage_start

    if current_stage != stage:
        if current_stage is not None:
            elapsed = time.perf_counter() - stage_start
            stage_times[current_stage] = elapsed
            print(f"{current_stage} took {elapsed:.2f} sec")
        current_stage = stage
        stage_start = time.perf_counter()
       
current_stage = None
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
auth_state = "LIVENESS"
replay_checked = False
GOOD_FRAMES_REQUIRED = 2
wait_start = 0
embeddings = deque(maxlen=GOOD_FRAMES_REQUIRED)
challenge_stage_done = False
screen_attack = False
quality_checked = False
screen_checked = False
last_liveness_score = None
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
    det_size=(416,416)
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

        data = request.get_json()
        candidate_voter_id = data.get("candidate_voter_id")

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
        cursor.execute("""
UPDATE votes
SET votes = votes + 1
WHERE voter_id = ?
""", (candidate_voter_id,))
        conn.commit()

        conn.close()

        print("\n✅ VOTE SUBMITTED")
        print(f"Voter ID: {voter_id}")
        print(f"Candidate ID: {candidate_voter_id}")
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
   global last_liveness_score
   global screen_attack
   
   if screen_attack:
    reset_auth()
    return jsonify({
        "status": "RESTART VERIFICATION",
        "verified": False,
        "restart": True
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
    # ---------- Face Quality ----------
   global quality_checked
   
   if not quality_checked:
           t_quality = time.perf_counter()
           good, message = FaceQuality.is_good_face(
           face_crop,
           frame,
           bbox
           )
           if not good:
             return jsonify({
               "status": message,
               "verified": False
           })
           print(f"Quality: {(time.perf_counter()-t_quality)*1000:.1f} ms")
   quality_checked = True
        
       
       # ---------- Screen Flicker ----------
   global screen_checked
   if not screen_checked:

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

    screen_checked = True
   
   global auth_state
   global challenge_stage_done
  
   
# ---------------- HEAD POSE ----------------
   if auth_state in ["HEAD_LEFT","HEAD_RIGHT"]:
    enter_stage("HEAD")
    passed, message = head_pose.check(frame,auth_state)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    adaptive.add(True,20)
    challenge.complete()
    if challenge.finished():
       auth_state = "SECOND_CHECK"
       return jsonify({
        "status": "CHECKS PASSED",
        "verified": False
    })
    auth_state = challenge.get()
    next_challenge = auth_state
    messages = {

    "HEAD_LEFT": "TURN YOUR HEAD LEFT",

    "HEAD_RIGHT": "TURN YOUR HEAD RIGHT",

    "BLINK": "PLEASE BLINK",

    "MOUTH": "OPEN YOUR MOUTH"

}

    return jsonify({
    "status": messages[next_challenge],
    "verified": False
})
# ---------------- BLINK ----------------
   if auth_state == "BLINK":
    enter_stage("BLINK")
    passed, message = blink.check(frame)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    if passed:
     adaptive.add(True, 20)
     challenge.complete()
     if challenge.finished():
        auth_state = "SECOND_CHECK"
        return jsonify({
        "status": "CHECKS PASSED",
        "verified": False
    })

     auth_state = challenge.get()
     next_challenge = auth_state
     messages = {

    "HEAD_LEFT": "TURN YOUR HEAD LEFT",

    "HEAD_RIGHT": "TURN YOUR HEAD RIGHT",

    "BLINK": "PLEASE BLINK",

    "MOUTH": "OPEN YOUR MOUTH"

}
    return jsonify({
    "status": messages[next_challenge],
    "verified": False
})
# ---------------- MOUTH ----------------
   if auth_state == "MOUTH":
    enter_stage("MOUTH")
    passed, message = mouth.check(frame)
    if not passed:
        return jsonify({
            "status": message,
            "verified": False
        })
    if passed:
     adaptive.add(True,20)
     challenge.complete()
     if challenge.finished():
        auth_state = "SECOND_CHECK"
        return jsonify({
        "status": "CHECKS PASSED",
        "verified": False
    })
     auth_state = challenge.get()
     next_challenge = auth_state
     messages = {

    "HEAD_LEFT": "TURN YOUR HEAD LEFT",

    "HEAD_RIGHT": "TURN YOUR HEAD RIGHT",

    "BLINK": "PLEASE BLINK",

    "MOUTH": "OPEN YOUR MOUTH"

}
     return jsonify({
    "status": messages[next_challenge],
    "verified": False
})
   if auth_state=="SECOND_CHECK":
    texture_ok = True
    depth_ok = True
         
    if not quality_checked:
               t_quality = time.perf_counter()
               good, message = FaceQuality.is_good_face(
               face_crop,
               frame,
               bbox
               )
               if not good:
                 return jsonify({
                   "status": message,
                   "verified": False
               })
               
    quality_checked = True
            
    if last_liveness_score is None:
     reset_auth()
     return jsonify({
        "status": "RESTART VERIFICATION",
        "verified": False
    })
    if last_liveness_score < 0.95:
            texture_ok,_=texture.check(face_crop)
            if not texture_ok:
              print("Texture Failed")
    if last_liveness_score < 0.90:
        depth_ok,_=depth_checker.check(frame)
        if not depth_ok:
             print("Depth Failed")
    suspicious = 0
    if not texture_ok:
       suspicious += 1
    if not depth_ok:
       suspicious += 1
    if screen_attack:
       suspicious += 1
    
    if suspicious >= 2:
      reset_auth()
      return jsonify({
        "status":"REPLAY / SPOOF DETECTED",
        "verified":False
    })
    if last_liveness_score < 0.95:
        adaptive.add(True,10)
    if last_liveness_score < 0.90:
        adaptive.add(True,10)
    if last_liveness_score < 0.85:
        adaptive.add(True,10)
    if quality_checked:
        adaptive.add(True,10)
    if screen_checked:
        adaptive.add(True,10)
    if not texture_ok:
       adaptive.add(False,15)
    if not depth_ok:
     adaptive.add(False,15)
    challenge_stage_done = True
    global wait_start
    wait_start = time.time()
    auth_state = "WAIT"
    return jsonify({
    "status": "KEEP LOOKING AT CAMERA",
    "verified": False
})
  
# ---------------- MINIFASNET ----------------
   if auth_state == "LIVENESS":
       global auth_start
       if auth_start == 0:
        auth_start = time.perf_counter()
       enter_stage("LIVENESS")
       live, score = liveness.check(face_crop)
       last_liveness_score = score
       print("MiniFASNet:", score)
       if live is None:
        return jsonify({
            "status": f"Liveness {liveness.real_frames}/2",
            "verified": False
        })
       if live is False:
        reset_auth()
        return jsonify({
            "status": "SPOOF DETECTED",
            "verified": False
        })
    # MiniFASNet passed
       adaptive.add(True, 30)
    # ALWAYS ask a random challenge
       challenge.new()
       auth_state = challenge.get()
       return jsonify({
        "status": "LIVENESS CHECKED PLEASE COMPLETE LIVENESS CHALLENGE",
        "verified": False
    })
    
   # ---------------- WAIT ----------------
   global replay_checked
   if auth_state == "WAIT":
    
    if time.time() - wait_start < 1.0:
        return jsonify({
            "status":"KEEP LOOKING AT CAMERA",
            "verified":False
        })

    replay_ok, msg = replay.check(frame)
    if replay_ok is None:
        return jsonify({
            "status":msg,
            "verified":False
        })
    if replay_ok is False:
      adaptive.add(False, 25)
      reset_auth()
      return jsonify({
        "status":"REPLAY ATTACK",
        "verified":False
    })

    if replay_ok is True:

    # Reject spoof before collecting embeddings
      if last_liveness_score < 0.80:
        reset_auth()
        return jsonify({
            "status": "LIVENESS FAILED",
            "verified": False
        })
      auth_state = "COLLECT"

      return jsonify({
        "status": "LIVE MOTION",
        "verified": False
    })
   if auth_state == "COLLECT":
    enter_stage("COLLECT")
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
     enter_stage("VERIFY")
     avg_embedding = np.mean(
        np.array(embeddings),
        axis=0
    )
     print("Final Score:", adaptive.score)
     print("VERIFY")
     

     decision = adaptive.decision(last_liveness_score)
     print("Adaptive Score :", adaptive.score)
     print("MiniFASNet Score :", last_liveness_score)

     if adaptive.score < 80:
      reset_auth()
      return jsonify({
        "status":"LOW TRUST SCORE",
        "verified":False
    })

     if decision == "REJECT":
      reset_auth()
      return jsonify({
         "status":"AUTHENTICATION FAILED",
        "verified":False
    })
     

     avg_embedding = avg_embedding.astype(np.float32)
     avg_embedding /= np.linalg.norm(avg_embedding)
     result = secure_verify(
     avg_embedding,
     connect_db
    )
     print("Result from TEE:", result)
     embeddings.clear()
     
     
     if result["success"]:

    # Save VERIFY stage time
         elapsed = time.perf_counter() - stage_start
         stage_times["VERIFY"] = elapsed

         total = time.perf_counter() - auth_start

         print("\n========== TIMING SUMMARY ==========")

         for stage, t in stage_times.items():
            print(f"{stage:<12}: {t:.2f} sec")

         print("------------------------------------")
         print(f"TOTAL        : {total:.2f} sec")
         print("====================================")

         stage_times.clear()

         reset_auth()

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
def reset_route():
    reset_auth()
    return jsonify({"success": True})
def reset_auth():
    global auth_state
    global challenge_stage_done
    global screen_attack
    global quality_checked
    global screen_checked
    global last_liveness_score
    global auth_start
    auth_start = 0
    last_liveness_score = None
    quality_checked = False
    screen_checked = False
    global current_stage
    global stage_start
    global wait_start
    wait_start = 0
    auth_state = "LIVENESS"
    challenge_stage_done = False
    screen_attack = False
    screen.prev_gray = None
    embeddings.clear()
    challenge.reset()
    liveness.reset()
    blink.reset()
    mouth.reset()
    head_pose.reset()
    adaptive.reset()
    replay.reset()
    screen.reset()
    global replay_checked
    replay_checked = False
    stage_times.clear()
    current_stage = None
    stage_start = time.perf_counter()



def collect_embedding(embedding, embeddings):

    global last_capture

    now = time.time()

    if len(embeddings) == 0:
        embeddings.append(embedding)
        last_capture = now
        return len(embeddings)

    if now - last_capture > 0.2:
        embeddings.append(embedding)
        last_capture = now

    return len(embeddings)

def generate_session_key(device_key, user_salt):
    nonce = secrets.token_bytes(32)

    message = user_salt.encode() + nonce

    session_key = hmac.new(
        device_key.encode(),
        message,
        hashlib.sha256
    ).digest()

    return session_key, nonce


def session_seed(session_key):
    return int.from_bytes(session_key[:8], "big")


def transform_embedding(embedding, session_key):

    seed = session_seed(session_key)

    rng = np.random.default_rng(seed)

    n = len(embedding)

    R = rng.normal(
        0,
        1,
        (n, n)
    ).astype(np.float32)

    Q, _ = np.linalg.qr(R)

    transformed = Q @ embedding

    transformed /= np.linalg.norm(transformed)

    return transformed.astype(np.float32)
def verify_embedding(embedding):

    embedding = embedding.astype(np.float32)
    embedding /= np.linalg.norm(embedding)

    DEVICE_KEY = "EDGE_DEVICE_SECRET"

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

    if not users:
        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    best_score = -1.0
    best_match = None

    for voter_id, name, db_blob, user_salt in users:

        # ==========================================
        # 1. Generate fresh session key
        # ==========================================

        session_key, nonce = generate_session_key(
            DEVICE_KEY,
            user_salt
        )

        print("Session nonce generated")

        # ==========================================
        # 2. Existing cancelable transformation
        # ==========================================

        query_template = create_cancelable_template(
            embedding,
            DEVICE_KEY,
            user_salt
        ).astype(np.float32)

        query_template /= np.linalg.norm(query_template)

        # ==========================================
        # 3. Load stored template
        # ==========================================

        stored_template = pickle.loads(
            db_blob
        ).astype(np.float32)

        stored_template /= np.linalg.norm(
            stored_template
        )

        # ==========================================
        # 4. Match
        # ==========================================

        score = cosine_similarity(
            query_template,
            stored_template
        )

        print(
            f"{name:20} Score = {score:.4f}"
        )

        if score > best_score:

            best_score = score

            best_match = {
                "voter_id": voter_id,
                "name": name
            }

    # ==========================================
    # 5. Decision
    # ==========================================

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

    print("\n========== SESSION BIOMETRIC MATCH ==========")
    print("Session Key : GENERATED")
    print("Matched User :", best_match["name"])
    print("Voter ID :", best_match["voter_id"])
    print("Score :", best_score)
    print("=============================================")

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
    voter_id,
    name,
    party
FROM candidates
WHERE status='approved'
""")

    rows = cursor.fetchall()
    conn.close()

    candidates = []

    for row in rows:
      candidates.append({
        "voter_id": row["voter_id"],
        "name": row["name"],
        "party": row["party"]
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