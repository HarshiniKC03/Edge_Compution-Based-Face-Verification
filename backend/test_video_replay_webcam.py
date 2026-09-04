import os
import sys
import cv2
import torch
import numpy as np
import mediapipe as mp

from collections import deque
from torchvision import transforms

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Face-Anti-Spoofing-main")

CHECKPOINT = os.path.join(
    BASE_DIR,
    "pretrained",
    "Task2_last_checkpoint.pkl"
)

sys.path.insert(0, MODEL_DIR)

from model_task2 import CNN_RNN


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------
SEQUENCE_LENGTH = 11

LABELS = {
    0: "REAL",
    1: "PRINT",
    2: "REPLAY"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------
print("=" * 70)
print("TASK2 REAL / PRINT / REPLAY WEBCAM TEST")
print("=" * 70)

print("Device:", DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

model = CNN_RNN()
model.load_state_dict(checkpoint["model_state"])
model.to(DEVICE)
model.eval()

print("✅ Task2 model loaded")
print("Sequence length:", SEQUENCE_LENGTH)


# ---------------------------------------------------------
# MEDIAPIPE FACE DETECTION
# ---------------------------------------------------------
mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)


# ---------------------------------------------------------
# CAMERA
# ---------------------------------------------------------
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

print("\nCamera started.")
print("Press Q to quit.")


# ---------------------------------------------------------
# SEQUENCE
# ---------------------------------------------------------
sequence = deque(maxlen=SEQUENCE_LENGTH)

last_label = "WAITING"
last_conf = 0.0


# ---------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    display = frame.copy()

    h, w = frame.shape[:2]

    # BGR -> RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_detector.process(rgb)

    if results.detections:

        # Take first detected face
        detection = results.detections[0]

        bbox = detection.location_data.relative_bounding_box

        x1 = int(bbox.xmin * w)
        y1 = int(bbox.ymin * h)

        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        x2 = x1 + bw
        y2 = y1 + bh

        # Padding
        pad_x = int(bw * 0.20)
        pad_y = int(bh * 0.20)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        face = frame[y1:y2, x1:x2]

        if face.size > 0:

            # Draw bbox
            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                2
            )

            # BGR -> RGB
            face_rgb = cv2.cvtColor(
                face,
                cv2.COLOR_BGR2RGB
            )

            # Resize + normalize
            tensor = transform(face_rgb)

            sequence.append(tensor)

    else:

        cv2.putText(
            display,
            "NO FACE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # -----------------------------------------------------
    # INFERENCE
    # -----------------------------------------------------
    if len(sequence) == SEQUENCE_LENGTH:

        input_tensor = torch.stack(
            list(sequence),
            dim=0
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            output = model(input_tensor)

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

            prediction = int(
                torch.argmax(probabilities).item()
            )

            confidence = float(
                probabilities[prediction].item()
            )

        last_label = LABELS[prediction]
        last_conf = confidence

    # -----------------------------------------------------
    # DISPLAY
    # -----------------------------------------------------
    cv2.putText(
        display,
        f"Prediction: {last_label}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Confidence: {last_conf * 100:.1f}%",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Task2 Real Print Replay Test",
        display
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ---------------------------------------------------------
# CLEANUP
# ---------------------------------------------------------
cap.release()
face_detector.close()
cv2.destroyAllWindows()

print("\nTest finished.")