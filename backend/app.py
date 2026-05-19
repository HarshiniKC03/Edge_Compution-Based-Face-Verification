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

# ================= HIDE INSIGHTFACE LOGS =================
original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = open(os.devnull, 'w')
sys.stderr = open(os.devnull, 'w')

import insightface
model = insightface.app.FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
model.prepare(ctx_id=0, det_size=(640,640))

# restore logs (so Flask prints normally)
sys.stdout.close()
sys.stderr.close()
sys.stdout = original_stdout
sys.stderr = original_stderr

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

        status TEXT DEFAULT 'pending'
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

# ================= REGISTER =================
@app.route("/register", methods=["POST"])
def register():
    try:
        data = request.json
       
        
        name = data.get("name")
        email = data.get("email")
        phone = data.get("phone")
        voter_id = data.get("voter_id")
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
            faces = model.get(frame)
            


            # allow first detected face
            if len(faces) < 1:
               continue

            face = faces[0]

            emb = faces[0].embedding

            emb = emb / np.linalg.norm(emb)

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

        if len(templates) <3:
            return jsonify({"success": False, "msg": "Face capture failed"})

        final_template = np.array(templates).mean(axis=0)

        final_template = np.where(
           final_template > 0.5,
              1,
              0
        )

        final_template = final_template.astype(np.uint8)

        conn = connect_db()
        cursor = conn.cursor()

        cursor.execute("""
        INSERT OR REPLACE INTO voters
        (name, email, phone, voter_id, template, user_salt, has_voted, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            name,
            email,
            phone,
            voter_id,
            pickle.dumps(final_template),
            user_salt,
            0,
            "pending"
        ))

        conn.commit()
        conn.close()
        
        print("\n✅ NEW REGISTRATION")
        print(f"Name: {name}")
        print(f"ID: {voter_id}")
        print(f"Status: pending")
        print("====================\n")
        return jsonify({"success": True})

    except Exception as e:
     print("ERROR:", str(e))
     return jsonify({"success": False, "error": str(e)})

# ================= VERIFY =================
@app.route("/verify", methods=["POST"])
def verify():
    try:
        file = request.files["image"]

        file_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        faces = model.get(frame)

        if len(faces) != 1:
            return jsonify({"success": False, "msg": "Show one face"})

        emb = faces[0].embedding

        emb = emb / np.linalg.norm(emb)

        DEVICE_KEY = "EDGE_DEVICE_SECRET"

        conn = connect_db()
        cursor = conn.cursor()

        cursor.execute("SELECT voter_id, name, template, user_salt, status FROM voters")
        users = cursor.fetchall()
        conn.close()

        best_score = 0
        best_match = None

        for user in users:
            voter_id, name, db_template_blob, user_salt, status = user

            db_template = pickle.loads(db_template_blob)

            query_template = create_cancelable_template(
              emb,
              DEVICE_KEY,
              user_salt
            )

            score = cosine_similarity(
              query_template,
              db_template
            )

            if score > best_score:
                best_score = score
                best_match = (voter_id, name, status)

        if best_score > 0.6:

            voter_id, name, user_status = best_match

            # 🔥 ALLOW ONLY ACCEPTED USERS
            if user_status != "accepted":
              return jsonify({
                "success": False,
                "msg": "User not approved",
                 "status": user_status
            })

            return jsonify({
               "success": True,
               "voter_id": voter_id,
               "name": name,
               "status": user_status,
               "confidence": float(best_score)
            })

        return jsonify({"success": False, "msg": "Face not recognized"})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# ================= SUBMIT VOTE =================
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

        # update vote status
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
# ================= GET VOTERS =================
@app.route("/get_voters", methods=["GET"])
def get_voters():

    conn = connect_db()

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
    SELECT
        name,
        email,
        phone,
        voter_id,
        status
    FROM voters
    """)

    rows = cursor.fetchall()

    conn.close()

    voters = []

    for row in rows:

        voters.append({

            "id": row["voter_id"],

            "govid": row["voter_id"],

            "name": row["name"],

            "email": row["email"],

            "phone": row["phone"],

            "status": row["status"]
        })

    return jsonify(voters)
# ================= REGISTER CANDIDATE =================
# ================= REGISTER CANDIDATE =================
@app.route("/register_candidate", methods=["POST"])
def register_candidate():

    try:

        data = request.json

        name = data.get("name")
        email = data.get("email")
        phone = data.get("phone")
        voter_id = data.get("voter_id")
        party = data.get("party")
        images = data.get("images")

        if not images or len(images) < 5:
            return jsonify({
                "success": False,
                "msg": "Need 5 images"
            })

        templates = []

        for img_data in images:

            if "," not in img_data:
                continue

            img_bytes = img_data.split(",")[1]

            img_array = np.frombuffer(
                base64.b64decode(img_bytes),
                np.uint8
            )

            frame = cv2.imdecode(
                img_array,
                cv2.IMREAD_COLOR
            )
            if frame is None:
              continue
            faces = model.get(frame)

            print("Faces Detected:", len(faces))

            # allow first detected face
            if len(faces) < 1:
               continue

            face = faces[0]

            emb = face.embedding

            emb = emb / np.linalg.norm(emb)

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

        if len(templates) < 3:

            return jsonify({
                "success": False,
                "msg": "Face capture failed"
            })

        final_template = np.array(
             templates
        ).mean(axis=0)

        final_template = np.where(
            final_template > 0.5,
            1,
            0
        )

        final_template = final_template.astype(np.uint8)

        conn = connect_db()

        cursor = conn.cursor()

        cursor.execute("""
        INSERT OR REPLACE INTO candidates
        (
            name,
            email,
            phone,
            voter_id,
            party,
            template,
            user_salt,
            status
        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            name,
            email,
            phone,
            voter_id,
            party,
            pickle.dumps(final_template),
            user_salt,
            "pending"
        ))

        conn.commit()

        conn.close()

        print("\n✅ NEW CANDIDATE")
        print(f"Name   : {name}")
        print(f"Party  : {party}")
        print(f"Status : pending")
        print("====================\n")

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

            "id": row["voter_id"],

            "govid": row["voter_id"],

            "name": row["name"],

            "email": row["email"],

            "phone": row["phone"],

            "party": row["party"],

            "status": row["status"]
        })

    return jsonify(candidates)
# ================= UPDATE STATUS =================
@app.route("/update_status", methods=["POST"])
def update_status():
    try:
        data = request.json
        voter_id = data.get("voter_id")
        status = data.get("status")

        conn = connect_db()
        cursor = conn.cursor()

        cursor.execute(
            "UPDATE voters SET status=? WHERE voter_id=?",
            (status, voter_id)
        )

        conn.commit()
        conn.close()
        

        print("\n🔄 STATUS UPDATED")
        print(f"ID: {voter_id}")
        print(f"New Status: {status}")
        print("====================\n")
        return jsonify({"success": True})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# ================= UPDATE CANDIDATE STATUS =================
@app.route("/update_candidate_status", methods=["POST"])
def update_candidate_status():

    try:

        data = request.json

        voter_id = data.get("voter_id")

        status = data.get("status")

        conn = connect_db()

        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE candidates
            SET status=?
            WHERE voter_id=?
            """,
            (status, voter_id)
        )

        conn.commit()

        conn.close()

        print("\n🔄 CANDIDATE STATUS UPDATED")
        print(f"ID: {voter_id}")
        print(f"Status: {status}")
        print("=========================\n")

        return jsonify({
            "success": True
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })
# ================= RUN =================
# ================= RUN =================
if __name__ == "__main__":

    import logging

    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)

    print("\n====================================")
    print("🚀 SECURE VOTING BACKEND RUNNING")
    print("====================================")
    print("Registration API :")
    print("http://127.0.0.1:5000/register")
    print("------------------------------------")
    print("Verification API :")
    print("http://127.0.0.1:5000/verify")
    print("------------------------------------")
    print("Vote API :")
    print("http://127.0.0.1:5000/submit_vote")
    print("====================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )