import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh


class EyeGazeDetector:

    def __init__(self):

        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.previous_ratio = None
        self.move_count = 0

    def ratio(self, iris, left, right):

        eye_width = right - left

        if eye_width == 0:
            return 0

        return (iris - left) / eye_width

    def check(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return False, "NO FACE"

        face = results.multi_face_landmarks[0]

        h, w = frame.shape[:2]

        # Right Eye
        left_corner = face.landmark[362]
        right_corner = face.landmark[263]
        iris = face.landmark[473]

        left = left_corner.x * w
        right = right_corner.x * w
        iris_x = iris.x * w

        ratio = self.ratio(
            iris_x,
            left,
            right
        )


        if self.previous_ratio is None:

            self.previous_ratio = ratio

            return False, "EYE:LOOK LEFT OR RIGHT"

        movement = abs(
            ratio -
            self.previous_ratio
        )

        self.previous_ratio = ratio

       

        if movement > 0.12:

            self.move_count += 1

        if self.move_count >= 2:

            self.previous_ratio = None
            self.move_count = 0

            return True, "EYE GAZE OK"

        return False, "EYE:LOOK LEFT OR RIGHT"
    def reset(self):
     self.previous_ratio = None
     self.move_count = 0