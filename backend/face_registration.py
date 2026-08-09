import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import sqlite3
import pickle
import insightface

from backend.security.tee.crypto import encrypt_template
from backend.security.tee.key_manager import get_device_key


# ================= MODEL =================

model = insightface.app.FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

model.prepare(
    ctx_id=0,
    det_size=(160, 160)
)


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
    user_salt TEXT,
    has_voted INTEGER DEFAULT 0,
    registered INTEGER DEFAULT 0
)
""")

conn.commit()


# ================= INPUT =================

name = input("Enter Name: ")
phone = input("Enter Phone: ")
email = input("Enter Email: ")
voter_id = input("Enter ID: ")


# ================= CHECK VOTER =================

cursor.execute("""
SELECT voter_id
FROM voters
WHERE LOWER(voter_id) = LOWER(?)
""", (voter_id,))

if not cursor.fetchone():

    print("❌ Voter ID not found in government list")

    conn.close()
    exit()


# ================= SECURITY =================

DEVICE_KEY = get_device_key()

# Unique random salt for this registration
user_salt = os.urandom(32).hex()


# ================= CAMERA =================

cap = cv2.VideoCapture(0)

cap.set(3, 640)
cap.set(4, 480)

embeddings = []

print("📸 Look at camera...")


while True:

    ret, frame = cap.read()

    if not ret:
        continue

    display = frame.copy()

    faces = model.get(frame)


    if len(faces) == 1 and len(embeddings) < 5:

        face = faces[0]

        # ================= ARC FACE =================

        emb = face.embedding.astype(np.float32)

        norm = np.linalg.norm(emb)

        if norm < 1e-8:
            continue

        emb /= norm

        embeddings.append(emb)

        box = face.bbox.astype(int)

        cv2.rectangle(
            display,
            (box[0], box[1]),
            (box[2], box[3]),
            (0, 255, 0),
            2
        )

        print(
            f"Captured {len(embeddings)}/5"
        )

        cv2.waitKey(600)

    else:

        cv2.putText(
            display,
            "Show one face",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )


    cv2.imshow(
        "Register",
        display
    )


    if cv2.waitKey(1) == 27:
        break


    if len(embeddings) == 5:
        break


cap.release()
cv2.destroyAllWindows()


# ================= CHECK CAPTURE =================

if len(embeddings) < 5:

    print("❌ Registration failed")

    conn.close()
    exit()


# ================= FINAL 512D EMBEDDING =================

final_embedding = np.mean(
    embeddings,
    axis=0
).astype(np.float32)


final_embedding /= (
    np.linalg.norm(final_embedding) + 1e-8
)


# ================= ENCRYPT =================

encrypted_template = encrypt_template(
    pickle.dumps(final_embedding)
)


# ================= SAVE =================

cursor.execute("""
UPDATE voters
SET
    name = ?,
    email = ?,
    phone = ?,
    template = ?,
    user_salt = ?,
    has_voted = 0,
    registered = 1
WHERE LOWER(voter_id) = LOWER(?)
""", (
    name,
    email,
    phone,
    encrypted_template,
    user_salt,
    voter_id
))


conn.commit()
conn.close()


print("✅ Registration Successful")
