import cv2
import requests
from collections import deque
from src.anti_spoof_predict import AntiSpoofPredict

# ================= ARC FACE =================
def send_to_arcface(face):
    try:
        _, img_encoded = cv2.imencode('.jpg', face)

        response = requests.post(
            "http://127.0.0.1:5000/verify",
            files={"image": img_encoded.tobytes()},
            timeout=5
        )

        if response.status_code != 200 or not response.text.strip():
            return {"status": "error"}

        return response.json()

    except:
        return {"status": "server_off"}


# ================= INIT =================
model = AntiSpoofPredict(0)
model_path = "./resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth"
model._load_model(model_path)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

verified_once = False

# 🔥 stability buffer
buffer = deque(maxlen=15)


# ================= LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 brightness fix
    frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=25)

    bbox = model.get_bbox(frame)

    if bbox is not None:
        x, y, w, h = bbox

        face = frame[y:y+h, x:x+w]

        if face.size != 0:
            face = cv2.resize(face, (80, 80))

            prediction = model.predict(face, model_path=None)
            label = prediction.argmax()
            score = prediction[0][label]

            # ignore weak frames
            if score < 0.5:
                continue

            buffer.append(label)

            # ================= STABLE DECISION =================
            if len(buffer) == 15:
                final_label = max(set(buffer), key=buffer.count)

                if final_label == 1:
                    text = f"REAL {score:.2f}"
                    color = (0, 255, 0)

                    # 🔥 CALL ARC FACE ONCE
                    if not verified_once:
                        print("\n✅ REAL detected (stable)")

                        result = send_to_arcface(face)

                        # ================= PRINT FULL DETAILS =================
                        if result["status"] == "success":
                            print("\n========= VERIFIED USER =========")
                            print(f"Name     : {result.get('name')}")
                            print(f"Email    : {result.get('email') or 'N/A'}")
                            print(f"Phone    : {result.get('phone') or 'N/A'}")
                            print(f"ID       : {result.get('id')}")
                            print(f"Voted    : {result.get('has_voted') if result.get('has_voted') is not None else 'N/A'}")

                            score_val = result.get("score")
                            if score_val is not None:
                                print(f"Score    : {score_val:.4f}")
                            else:
                                print("Score    : N/A")

                            print("================================\n")

                        elif result["status"] == "not_match":
                            print("❌ Face not recognized")

                        elif result["status"] == "no_face":
                            print("❌ No face detected")

                        elif result["status"] == "server_off":
                            print("❌ Backend server not running")

                        else:
                            print("❌ Verification error")

                        verified_once = True

                else:
                    text = f"SPOOF {score:.2f}"
                    color = (0, 0, 255)

            else:
                text = "Detecting..."
                color = (255, 255, 0)

            # ================= DRAW =================
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    cv2.imshow("FINAL SYSTEM", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()