import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh


class MouthMotionDetector:

    def __init__(self):
     self.face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
     self.opened = False
    def distance(self, p1, p2):

        return np.linalg.norm(np.array(p1) - np.array(p2))

    def check(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return False, "NO FACE"

        face = results.multi_face_landmarks[0]

        h, w = frame.shape[:2]

        upper = face.landmark[13]
        lower = face.landmark[14]

        left = face.landmark[61]
        right = face.landmark[291]

        upper = (upper.x*w, upper.y*h)
        lower = (lower.x*w, lower.y*h)

        left = (left.x*w, left.y*h)
        right = (right.x*w, right.y*h)

        vertical = self.distance(
            upper,
            lower
        )

        horizontal = self.distance(
            left,
            right
        )

        if horizontal == 0:
            return False, "NO FACE"

        mar = vertical / horizontal

        OPEN_THRESHOLD = 0.35
        CLOSE_THRESHOLD = 0.22
        print(f"MAR: {mar:.3f}")
        if not self.opened:

            if mar > OPEN_THRESHOLD:
                self.opened = True
                return False, "CLOSE YOUR MOUTH"

            return False, "OPEN YOUR MOUTH"

        else:

            if mar < CLOSE_THRESHOLD:
                self.opened = False
                return True, "MOUTH OK"

            return False, "CLOSE YOUR MOUTH"
    def reset(self):
        self.opened = False