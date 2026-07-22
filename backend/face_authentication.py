import cv2
import numpy as np
import sqlite3
import json
import face_recognition

# load projection matrix
P = np.load("projection_matrix.npy")

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# connect database
conn = sqlite3.connect("voters.db")
cursor = conn.cursor()

cursor.execute("SELECT voter_id,name,email,phone,id_number,template,has_voted FROM voters")
voters = cursor.fetchall()

cap = cv2.VideoCapture(0)

print("🔐 Look at the camera for authentication")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()
templates = []

while True:

    ret, frame = cap.read()
    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 🔥 FACE RECOGNITION (same as backend)
    face_locations = face_recognition.face_locations(rgb)

    if len(face_locations) > 0:

        encodings = face_recognition.face_encodings(rgb, face_locations)

        if len(encodings) == 0:
            continue

        embedding = encodings[0]

        # normalize
        embedding = embedding / np.linalg.norm(embedding)

        # cancelable transform
        T_new = np.dot(P, embedding)

        templates.append(T_new)

        print(f"📸 Captured frame: {len(templates)}/5")

        # use 5 frames
        if len(templates) == 5:

            final_template = np.mean(templates, axis=0)

            best_score = -1
            best_match = None

            for voter in voters:

                voter_id, name, email, phone, id_number, template, has_voted = voter

                # 🔥 SAFE LOAD (NO eval)
                stored_template = np.array(json.loads(template))

                score = cosine_similarity(final_template, stored_template)

                print(f"Checking: {name} → Score: {round(score,4)}")

                if score > best_score:
                    best_score = score
                    best_match = voter

            print("\nBest Score:", round(best_score,4))

            if best_score > 0.90:

                voter_id, name, email, phone, id_number, template, has_voted = best_match

                print("\n✅ Authentication Successful")
                print("👤 Name:", name)
                print("📧 Email:", email)
                print("📱 Phone:", phone)
                print("🆔 ID:", id_number)

                if has_voted == 1:
                    print("❌ You already voted")
                else:
                    print("✅ You can vote")

            else:
                print("❌ Face not recognized")

            break

    cv2.imshow("Authentication", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()