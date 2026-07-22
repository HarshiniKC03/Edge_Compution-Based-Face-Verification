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
from tee.crypto import encrypt_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_DIR = os.path.join(
    BASE_DIR,
    "antispoof_env"
)
if FACE_DIR not in sys.path:
    sys.path.append(FACE_DIR)

from auth.quality import FaceQuality

from auth.liveness import LivenessDetector


sys.path.append(
    r"C:\Users\harsh\OneDrive\Desktop\PROJECT\Silent-Face-Anti-Spoofing-master"
)

from recognition import FaceRecognizer
print("Loading Face Recognition...")
recognizer = FaceRecognizer()
print("Loading Liveness Detector...")
liveness = LivenessDetector()
print("Face Authentication Ready.")

# ================= APP =================
app = Flask(__name__)
CORS(app)

from database import (
    insert_user,
    voter_exists,
    is_registered
)
# ================= DB =================
def connect_db():
    DB_PATH = os.path.join(
        os.path.dirname(__file__),
        "voters.db"
    )

    conn = sqlite3.connect(DB_PATH)
    return conn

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



# ================= REGISTER =================
@app.route("/register", methods=["POST"])
def register():
    try:
        data = request.json
       
        
        name = data.get("name")
        email = data.get("email")
        phone = data.get("phone")
        voter_id = data.get("voter_id")
        existing_voter = voter_exists(voter_id)
        if not existing_voter:
         return jsonify({
           "success": False,
           "msg": "Invalid Voter ID"
         })
        if is_registered(voter_id):
          return jsonify({
           "success": False,
           "msg": "Already Registered"
          })
        
        images = data.get("images")

        if not images or len(images) < 5:
            return jsonify({"success": False, "msg": "Need 5 images"})

        templates = []
        
        for img_data in images:
            if "," not in img_data:
              continue

            img_bytes = img_data.split(",")[1]
            img_array = np.frombuffer(
                base64.b64decode(img_bytes), np.uint8
            )
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
           
            if frame is None:
               continue
            # Face Detection
            embedding, face = recognizer.get_embedding(frame)

            if embedding is None:
              continue
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
              continue
# Blur Check
            good, message = FaceQuality.is_good_face(face_crop,frame,bbox)
            if not good:
              continue
# Liveness Check
            live, score = liveness.check_single(face_crop)
            if live is not True:
               continue
            emb = embedding.astype(np.float32)
            emb /= np.linalg.norm(emb)
            DEVICE_KEY = "EDGE_DEVICE_SECRET"
            user_salt = hashlib.sha256(
               voter_id.encode()
            ).hexdigest()
            template = create_cancelable_template(
                emb,
                DEVICE_KEY,
                user_salt
            )
            templates.append(template)

        if len(templates) <5:
            return jsonify({"success": False, "msg": "Face capture failed"})
        liveness.reset()
        final_template = np.array(templates).mean(axis=0)
        final_template = final_template.astype(np.float32)
        final_template /= np.linalg.norm(final_template)
        template_blob = pickle.dumps(final_template)
        encrypted_blob = encrypt_template(template_blob)
        insert_user(
            voter_id,
            name,
            email,
            phone,
            encrypted_blob,
            user_salt
         )
        
        print("====================\n")
        print("\n✅ NEW VOTER REGISTRATION")
        print(f"Name: {name}")
        print(f"ID: {voter_id}")
        print("====================\n")
        return jsonify({"success": True})

    except Exception as e:
     print("ERROR:", str(e))
     return jsonify({"success": False, "error": str(e)})

# ================= GET VOTER =================
@app.route("/get_voter/<voter_id>", methods=["GET"])
def get_voter(voter_id):
    
    conn = connect_db()

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""

    SELECT name, registered

    FROM voters

    WHERE LOWER(voter_id)=LOWER(?)

    """, (voter_id,))

    voter = cursor.fetchone()

    conn.close()

    if not voter:

        return jsonify({

            "success": False,

            "msg": "Invalid Voter ID"

        })

    if voter["registered"] == 1:

     return jsonify({

        "success": False,

        "msg": "Already Registered"

    })

    return jsonify({

    "success": True,

    "name": voter["name"]

})

# ================= GET VOTERS =================
@app.route('/get_voters')
def get_voters():

    DB_PATH = os.path.join(
    os.path.dirname(__file__),
    "voters.db"
    )

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM voters")

    rows = cursor.fetchall()

    voters = []

    for row in rows:

        voters.append({

            "voter_id": row[0],
            "name": row[1],
            "email": row[2],
            "phone": row[3],
            "face_encoding":None,
            "face_hash": str(row[5]),
            "approved": row[6],
            "registered": row[7]

        })

    conn.close()

    return jsonify(voters)
# ================= REGISTER CANDIDATE =================
# ================= REGISTER CANDIDATE =================
@app.route("/register_candidate", methods=["POST"])
def register_candidate():

    try:

        data = request.json

        voter_id = data.get("voter_id")
        name = data.get("name")
        email = data.get("email")
        phone = data.get("phone")
        party = data.get("party")

        conn = connect_db()

        cursor = conn.cursor()

        cursor.execute("""

        INSERT INTO candidates
        (
            name,
            email,
            phone,
            voter_id,
            party,
            status
        )

        VALUES (?, ?, ?, ?, ?, ?)

        """, (

            name,
            email,
            phone,
            voter_id,
            party,
            "pending"

        ))

        conn.commit()

        conn.close()

        return jsonify({
            "success": True
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })
# ================= GET CANDIDATES =================
# ================= GET CANDIDATES =================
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
    
    conn.close()
    return jsonify(candidates)
    

@app.route("/update_candidate_status", methods=["POST"])
def update_candidate_status():

    data = request.json

    voter_id = data.get("voter_id")
    status = data.get("status")

    DB_PATH = os.path.join(
    os.path.dirname(__file__),
    "voters.db"
    )

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE candidates
        SET status = ?
        WHERE voter_id = ?
        """,
        (status, voter_id)
    )

    conn.commit()
    conn.close()

    return jsonify({
        "success": True
    })

# ================= RUN =================
if __name__ == "__main__":

    import logging

    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    print("\n====================================")
    print("REGISTER BACKEND RUNNING")
    print("====================================")
    print("Registration API:")
    print("http://127.0.0.1:5001/register")
    print("------------------------------------")
    print("Get Voters:")
    print("http://127.0.0.1:5001/get_voters")
    print("------------------------------------")
    print("Candidate APIs:")
    print("http://127.0.0.1:5001/register_candidate")
    print("http://127.0.0.1:5001/get_candidates")
    print("====================================\n")
    app.run(
    host="127.0.0.1",
    port=5001,
    debug=False,
    threaded=True
)