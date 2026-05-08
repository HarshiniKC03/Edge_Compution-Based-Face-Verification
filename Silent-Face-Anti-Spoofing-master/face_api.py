import warnings
warnings.filterwarnings("ignore")

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np
import requests
import time
import logging

logging.getLogger("mediapipe").setLevel(logging.ERROR)

from collections import deque
from src.anti_spoof_predict import AntiSpoofPredict


# ================= ARC FACE =================
def send_to_arcface(face):

    try:
        _, img_encoded = cv2.imencode(".jpg", face)

        files = {
            "image": (
                "face.jpg",
                img_encoded.tobytes(),
                "image/jpeg"
            )
        }

        response = requests.post(
            "http://127.0.0.1:5000/verify",
            files=files,
            timeout=5
        )

        if response.status_code != 200:
            return {"status": "server_error"}

        data = response.json()

        # accepted users only
        if data.get("success") is True:

            if data.get("status") != "accepted":

                return {
                    "status": "not_allowed",
                    "user_status": data.get("status")
                }

            return {
                "status": "success",
                "name": data.get("name"),
                "id": data.get("voter_id"),
                "score": data.get("confidence"),
                "user_status": data.get("status")
            }

        return {"status": "not_match"}

    except:
        return {"status": "server_off"}


# ================= INIT MINIFASNET =================
model = AntiSpoofPredict(0)

model_path = (
    "./resources/anti_spoof_models/"
    "2.7_80x80_MiniFASNetV2.pth"
)

model._load_model(model_path)


# ================= MEDIAPIPE =================
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ================= CAMERA =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():

    print("❌ Camera not working")
    exit()


# ================= VARIABLES =================
verified_once = False

buffer = deque(maxlen=10)

prev_gray = None

head_motion_score = 0
eye_motion_score = 0
mouth_motion_score = 0
optical_flow_score = 0

prev_nose_x = None
prev_eye_x = None
prev_mouth_gap = None

# timeout
start_time = time.time()

TIME_LIMIT = 15


# ================= LOOP =================
while True:

    ret, frame = cap.read()

    if not ret:
        continue

    # ================= LIGHT FIX =================
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    frame = cv2.merge((l, a, b))

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_LAB2BGR
    )

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # ================= MEDIAPIPE =================
    results = face_mesh.process(rgb)

    passive_live = False

    if results.multi_face_landmarks:

        landmarks = (
            results.multi_face_landmarks[0]
        )

        # nose
        nose = landmarks.landmark[1]

        nose_x = int(
            nose.x * frame.shape[1]
        )

        # eye
        left_eye = landmarks.landmark[33]

        eye_x = int(
            left_eye.x * frame.shape[1]
        )

        # mouth
        upper_lip = landmarks.landmark[13]
        lower_lip = landmarks.landmark[14]

        mouth_gap = abs(
            upper_lip.y - lower_lip.y
        )

        # head motion
        if prev_nose_x is not None:

            movement = abs(
                nose_x - prev_nose_x
            )

            head_motion_score += movement

        prev_nose_x = nose_x

        # eye motion
        if prev_eye_x is not None:

            eye_move = abs(
                eye_x - prev_eye_x
            )

            eye_motion_score += eye_move

        prev_eye_x = eye_x

        # mouth motion
        if prev_mouth_gap is not None:

            mouth_move = abs(
                mouth_gap - prev_mouth_gap
            )

            mouth_motion_score += mouth_move

        prev_mouth_gap = mouth_gap

    # ================= OPTICAL FLOW =================
    gray_flow = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    if prev_gray is not None:

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            gray_flow,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0
        )

        magnitude, _ = cv2.cartToPolar(
            flow[..., 0],
            flow[..., 1]
        )

        optical_flow_score = magnitude.mean()

    prev_gray = gray_flow

    # ================= PASSIVE LIVENESS =================
    live_checks = 0

    if head_motion_score > 8:
      live_checks += 1

    if eye_motion_score > 3:
      live_checks += 1

    if mouth_motion_score > 0.002:
      live_checks += 1

    if optical_flow_score > 0.15:
      live_checks += 1

    # require any 2 conditions
    if live_checks >= 2:
       passive_live = True

    # ================= FACE DETECTION =================
    bbox = model.get_bbox(frame)

    if bbox is not None:

        x, y, w, h = bbox

        margin = 10

        x1 = max(0, x - margin)
        y1 = max(0, y - margin)

        x2 = min(
            frame.shape[1],
            x + w + margin
        )

        y2 = min(
            frame.shape[0],
            y + h + margin
        )

        face = frame[y1:y2, x1:x2]

        if face is None or face.size == 0:
            continue

        try:
            face = cv2.resize(face, (80, 80))

        except:
            continue

        # ================= MINIFASNET =================
        try:

            prediction = model.predict(
                face,
                model_path=None
            )

        except:
            continue

        label = prediction.argmax()

        score = prediction[0][label]

        if score < 0.75:
            continue

        buffer.append(label)

        # ================= STABLE DECISION =================
        if len(buffer) == 10:

            real_count = buffer.count(1)
            spoof_count = buffer.count(0)

            if real_count >= 6:
                final_label = 1

            elif spoof_count >= 6:
                final_label = 0

            else:
                final_label = -1

            # ================= REAL =================
            if (
                final_label == 1
                and passive_live
            ):

                text = f"REAL {score:.2f}"

                color = (0, 255, 0)

                if not verified_once:

                    face_rgb = cv2.cvtColor(
                        face,
                        cv2.COLOR_BGR2RGB
                    )

                    result = send_to_arcface(
                        face_rgb
                    )

                    status = result.get("status")

                    # ================= VERIFIED =================
                    if status == "success":

                        print(
                            "\n========= VERIFIED USER ========="
                        )

                        print(
                            f"Name  : {result.get('name')}"
                        )

                        print(
                            f"ID    : {result.get('id')}"
                        )

                        print(
                            f"Score : {result.get('score')}"
                        )

                        print(
                            "================================\n"
                        )

                        verified_once = True

                        cv2.putText(
                            frame,
                            "ACCESS GRANTED",
                            (40, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            (0, 255, 0),
                            3
                        )

                        cv2.imshow(
                            "FINAL SYSTEM",
                            frame
                        )

                        cv2.waitKey(2000)

                        break

                    elif status == "not_allowed":

                        text = "NOT APPROVED"
                        color = (0, 0, 255)

                    elif status == "not_match":

                        text = "FACE NOT MATCHED"
                        color = (0, 0, 255)

                    else:

                        text = "VERIFICATION FAILED"
                        color = (0, 0, 255)

            # ================= SPOOF =================
            elif final_label == 0:

                text = f"SPOOF {score:.2f}"

                color = (0, 0, 255)

            # ================= WAIT =================
            else:

                text = "ANALYZING..."

                color = (0, 255, 255)

        else:

            text = "DETECTING..."

            color = (255, 255, 0)

        # ================= DRAW =================
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

    # ================= TIMEOUT =================
    elapsed = time.time() - start_time

    if not verified_once and elapsed > TIME_LIMIT:

        cv2.putText(
            frame,
            "SPOOF DETECTED",
            (40, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )

        cv2.imshow(
            "FINAL SYSTEM",
            frame
        )

        print("\n❌ SPOOF DETECTED")

        cv2.waitKey(3000)

        break

    # ================= SHOW =================
    cv2.imshow(
        "FINAL SYSTEM",
        frame
    )

    # ESC TO EXIT
    if cv2.waitKey(1) == 27:
        break


# ================= CLEANUP =================
cap.release()

cv2.destroyAllWindows()