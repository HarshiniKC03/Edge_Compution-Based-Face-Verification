import cv2
import mediapipe as mp
import numpy as np


mp_face_mesh = mp.solutions.face_mesh


class BlinkDetector:

    def __init__(self):
        # Lazy initialization or fallback face mesh
        self._face_mesh = None

        # Blink state
        self.eye_closed = False
        self.blink_count = 0

        # Responsive thresholds:
        # Below this = eye considered closed
        self.CLOSED_THRESHOLD = 0.24

        # Above this after closing = blink completed
        self.OPEN_THRESHOLD = 0.26

        self.frame_count = 0
        self.closed_frame = None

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

    # ==========================================
    # DISTANCE
    # ==========================================

    @staticmethod
    def distance(p1, p2):
        return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))

    # ==========================================
    # EAR
    # ==========================================

    def EAR(self, eye):
        A = self.distance(eye[1], eye[5])
        B = self.distance(eye[2], eye[4])
        C = self.distance(eye[0], eye[3])

        if C < 1e-6:
            return 1.0

        return (A + B) / (2.0 * C)

    # ==========================================
    # CHECK BLINK
    # ==========================================

    def check(self, frame=None, landmarks=None, frame_shape=None):
        self.frame_count += 1

        left_eye_idx = [33, 160, 158, 133, 153, 144]
        right_eye_idx = [362, 385, 387, 263, 373, 380]

        # Fast path: use pre-extracted landmarks if available
        if landmarks is not None and frame_shape is not None:
            h, w = frame_shape[:2]
            left_eye = [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in left_eye_idx]
            right_eye = [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in right_eye_idx]
        elif frame is not None:
            # Fallback path
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if not results.multi_face_landmarks:
                return False, "NO FACE"

            face = results.multi_face_landmarks[0]
            h, w = frame.shape[:2]
            left_eye = [(face.landmark[idx].x * w, face.landmark[idx].y * h) for idx in left_eye_idx]
            right_eye = [(face.landmark[idx].x * w, face.landmark[idx].y * h) for idx in right_eye_idx]
        else:
            return False, "NO FACE"

        # ------------------------------------------
        # Calculate EAR
        # ------------------------------------------
        leftEAR = self.EAR(left_eye)
        rightEAR = self.EAR(right_eye)
        ear = (leftEAR + rightEAR) / 2.0

        # Debug logging
        print(
            f"[BLINK FRAME {self.frame_count:03d}] "
            f"EAR={ear:.3f} "
            f"L={leftEAR:.3f} "
            f"R={rightEAR:.3f}"
        )

        # ==========================================
        # EYE CLOSED
        # ==========================================
        if ear < self.CLOSED_THRESHOLD:
            if not self.eye_closed:
                self.eye_closed = True
                self.closed_frame = self.frame_count
                print(
                    f">>> BLINK STARTED "
                    f"| Frame={self.frame_count} "
                    f"| EAR={ear:.3f}"
                )
            return False, "BLINK"

        # ==========================================
        # EYE OPEN AFTER CLOSED (Blink Complete)
        # ==========================================
        if self.eye_closed and ear >= self.OPEN_THRESHOLD:
            print("==========================================")
            print(">>> BLINK DETECTED")
            print(f">>> Closed Frame : {self.closed_frame}")
            print(f">>> Open Frame   : {self.frame_count}")
            print(f">>> Open EAR     : {ear:.3f}")
            print("==========================================")

            self.eye_closed = False
            self.closed_frame = None
            self.blink_count += 1
            return True, "BLINK OK"

        # ==========================================
        # STILL WAITING FOR EYES TO OPEN
        # ==========================================
        if self.eye_closed:
            return False, "BLINK"

        # ==========================================
        # EYES OPEN / WAITING FOR BLINK
        # ==========================================
        return False, "PLEASE BLINK"

    # ==========================================
    # RESET
    # ==========================================

    def reset(self):
        self.eye_closed = False
        self.blink_count = 0
        self.frame_count = 0
        self.closed_frame = None
