import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh


class BlinkDetector:

    def __init__(self):

        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.blink_count = 0
        self.eye_closed = False

    def distance(self, p1, p2):

        return np.linalg.norm(np.array(p1) - np.array(p2))

    def EAR(self, eye):

        A = self.distance(eye[1], eye[5])
        B = self.distance(eye[2], eye[4])
        C = self.distance(eye[0], eye[3])

        return (A + B) / (2.0 * C)

    def check(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return False, "NO FACE"

        face = results.multi_face_landmarks[0]

        h, w = frame.shape[:2]

        left_eye_idx = [33,160,158,133,153,144]

        right_eye_idx = [362,385,387,263,373,380]

        left_eye = []

        right_eye = []

        for idx in left_eye_idx:

            p = face.landmark[idx]

            left_eye.append(
                (p.x*w, p.y*h)
            )

        for idx in right_eye_idx:

            p = face.landmark[idx]

            right_eye.append(
                (p.x*w, p.y*h)
            )

        leftEAR = self.EAR(left_eye)

        rightEAR = self.EAR(right_eye)

        ear = (leftEAR + rightEAR) / 2

        THRESHOLD = 0.21

        if ear < THRESHOLD:

            self.eye_closed = True

            return False, "BLINK"

        if self.eye_closed:

            self.blink_count += 1

            self.eye_closed = False

        if self.blink_count >= 1:

            self.blink_count = 0

            return True, "BLINK OK"

        return False, "PLEASE BLINK"
    def reset(self):
     self.blink_count = 0
     self.eye_closed = False