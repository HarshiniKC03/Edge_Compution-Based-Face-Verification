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

        self.previous_mar = None
        self.move_count = 0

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

        
        if self.previous_mar is None:

            self.previous_mar = mar

            return False, "OPEN YOUR MOUTH"

        movement = abs(
            mar -
            self.previous_mar
        )

        self.previous_mar = mar

        

        if movement > 0.05:
            self.move_count += 1

        if self.move_count >= 2:

            self.previous_mar = None
            self.move_count = 0

            return True, "MOUTH OK"

        return False, "OPEN YOUR MOUTH"
    def reset(self):
     self.previous_ratio = None
     self.move_count = 0