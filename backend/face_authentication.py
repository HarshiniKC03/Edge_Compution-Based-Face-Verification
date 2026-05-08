# ================= CLEAN LOGS =================
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ORT_LOGGING_LEVEL"] = "ERROR"

import warnings
warnings.filterwarnings("ignore")

# ================= IMPORTS =================
import cv2
import numpy as np
import sqlite3
import json
import contextlib

# ================= LOAD MODEL (SILENT) =================
with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
    import insightface
    model = insightface.app.FaceAnalysis(
        name="buffalo_l",
        providers=['CPUExecutionProvider']
    )
    model.prepare(ctx_id=0, det_size=(160,160))

# ================= LOAD MATRIX =================
P = np.load("projection_matrix.npy")

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ================= DATABASE =================
conn = sqlite3.connect("voters.db")
cursor = conn.cursor()

# NEW STRUCTURE (no voter_id)
cursor.execute("SELECT name, email, phone, id, template, has_voted FROM voters")
voters = cursor.fetchall()

if len(voters) == 0:
    print("❌ No users registered.")
    exit()

# ================= CAMERA =================
cap = cv2.VideoCapture(0)

templates = []

print("🔐 Look at camera...")

# ================= LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    display = frame.copy()

    faces = model.get(frame)

    if len(faces) == 1:
        face = faces[0]

        # draw box
        box = face.bbox.astype(int)
        cv2.rectangle(display, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)

        # embedding
        emb = face.embedding
        emb = emb / np.linalg.norm(emb)

        templates.append(np.dot(P, emb))

        cv2.putText(display, f"Captured {len(templates)}/5",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    else:
        cv2.putText(display, "Show ONE face",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Face Authentication", display)

    if cv2.waitKey(1) == 27:
        break

    if len(templates) == 5:
        break

cap.release()
cv2.destroyAllWindows()

# ================= MATCH =================
final_template = np.mean(templates, axis=0)

best_score = -1
best_match = None

for voter in voters:
    name, email, phone, id_number, stored_template, has_voted = voter

    stored = np.array(json.loads(stored_template))
    score = cosine_similarity(final_template, stored)

    if score > best_score:
        best_score = score
        best_match = voter

# ================= RESULT =================
print("\n=========== RESULT ===========")

if best_score > 0.65:
    name, email, phone, id_number, stored_template, has_voted = best_match

    print("✅ Authentication Successful\n")

    print("========= AUTHENTICATED USER =========")
    print(f"""
Name     : {name}
Email    : {email}
Phone    : {phone}
ID       : {id_number}
Voted    : {has_voted}
Score    : {round(best_score,4)}
-----------------------------------------
""")
    print("======================================")

else:
    print("❌ Face not recognized")
    print("Score:", round(best_score,4))