import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh


class DepthLiveness:

    def __init__(self):
        self._face_mesh = None

        # Stable facial landmarks
        self.landmark_ids = [
            1,    # Nose tip
            33,   # Left eye outer
            133,  # Left eye inner
            263,  # Right eye outer
            362,  # Right eye inner
            61,   # Left mouth
            291,  # Right mouth
            199,  # Chin
            10,   # Forehead
            234,  # Left cheek
            454   # Right cheek
        ]

    @property
    def face_mesh(self):
        if self._face_mesh is None:
            self._face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        return self._face_mesh

    def check(self, frame=None, landmarks=None):
        if landmarks is not None:
            depths = [landmarks[idx].z for idx in self.landmark_ids]
        elif frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if not results.multi_face_landmarks:
                return False, "NO FACE"

            face = results.multi_face_landmarks[0]
            depths = [face.landmark[idx].z for idx in self.landmark_ids]
        else:
            return False, "NO FACE"

        depth_variation = float(np.std(depths))
        print(f"Depth Variation: {depth_variation:.5f}")

        # Threshold (tune experimentally)
        if depth_variation > 0.05:
            return True, "DEPTH CHECK PASSED"

        return False, "FLAT FACE DETECTED"