import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import sqlite3
import pickle
import insightface

# ================= MODEL =================
model = insightface.app.FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
model.prepare(ctx_id=0, det_size=(160,160))

P = np.load("projection_matrix.npy")

# ================= DB =================
conn = sqlite3.connect("voters.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS voters (

    name TEXT,

    email TEXT,

    phone TEXT,

    voter_id TEXT PRIMARY KEY,

    template BLOB,

    has_voted INTEGER DEFAULT 0,

    status TEXT DEFAULT 'pending'
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS candidates (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    name TEXT,

    email TEXT,

    phone TEXT,

    voter_id TEXT UNIQUE,

    party TEXT,

    template BLOB,

    status TEXT DEFAULT 'pending'
)
""")

conn.commit()

# ================= INPUT =================
name = input("Enter Name: ")
phone = input("Enter Phone: ")
email = input("Enter Email: ")
voter_id = input("Enter ID: ")

# ================= CAMERA =================
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

templates = []

print("📸 Look at camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    display = frame.copy()
    faces = model.get(frame)

    if len(faces) == 1 and len(templates) < 5:
        face = faces[0]

        emb = face.embedding
        emb = emb / np.linalg.norm(emb)

        template = np.dot(P, emb)
        templates.append(template)

        box = face.bbox.astype(int)
        cv2.rectangle(display, (box[0],box[1]), (box[2],box[3]), (0,255,0), 2)

        print(f"Captured {len(templates)}/5")

        cv2.waitKey(600)

    else:
        cv2.putText(display, "Show one face", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Register", display)

    if cv2.waitKey(1) == 27:
        break

    if len(templates) == 5:
        break

cap.release()
cv2.destroyAllWindows()

if len(templates) < 5:
    print("❌ Registration failed")
    exit()

# ================= FINAL TEMPLATE =================
final_template = np.mean(templates, axis=0)

# ================= SAVE =================
cursor.execute("""
INSERT OR REPLACE INTO voters 
(name, email, phone, voter_id, template, has_voted, status)
VALUES (?, ?, ?, ?, ?, ?, ?)
""", (
    name,
    email,
    phone,
    voter_id,
    pickle.dumps(final_template),   # ✅ stored as BLOB
    0,
    "pending"
))

conn.commit()
conn.close()

print("✅ Registered Successfully")