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

        # Blink state
        self.eye_closed = False
        self.blink_count = 0

        # Separate thresholds
        # Below this = eye considered closed
        self.CLOSED_THRESHOLD = 0.20

        # Above this after closing = blink completed
        self.OPEN_THRESHOLD = 0.205

        self.frame_count = 0
        self.closed_frame = None

    # ==========================================
    # DISTANCE
    # ==========================================

    def distance(self, p1, p2):

        return np.linalg.norm(
            np.array(p1, dtype=np.float32) -
            np.array(p2, dtype=np.float32)
        )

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

    def check(self, frame):

        self.frame_count += 1

        # ------------------------------------------
        # Convert BGR -> RGB
        # ------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # ------------------------------------------
        # MediaPipe Face Mesh
        # ------------------------------------------

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:

            return False, "NO FACE"

        face = results.multi_face_landmarks[0]

        h, w = frame.shape[:2]

        # ------------------------------------------
        # Eye landmark indexes
        # ------------------------------------------

        left_eye_idx = [
            33, 160, 158,
            133, 153, 144
        ]

        right_eye_idx = [
            362, 385, 387,
            263, 373, 380
        ]

        # ------------------------------------------
        # Extract left eye
        # ------------------------------------------

        left_eye = []

        for idx in left_eye_idx:

            p = face.landmark[idx]

            left_eye.append(
                (p.x * w, p.y * h)
            )

        # ------------------------------------------
        # Extract right eye
        # ------------------------------------------

        right_eye = []

        for idx in right_eye_idx:

            p = face.landmark[idx]

            right_eye.append(
                (p.x * w, p.y * h)
            )

        # ------------------------------------------
        # Calculate EAR
        # ------------------------------------------

        leftEAR = self.EAR(left_eye)
        rightEAR = self.EAR(right_eye)

        ear = (leftEAR + rightEAR) / 2.0

        # ------------------------------------------
        # Debug
        # ------------------------------------------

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
        # EYE OPEN AFTER CLOSED
        # ==========================================

        if self.eye_closed and ear >= self.OPEN_THRESHOLD:

            print(
                "=========================================="
            )

            print(
                ">>> BLINK DETECTED"
            )

            print(
                f">>> Closed Frame : {self.closed_frame}"
            )

            print(
                f">>> Open Frame   : {self.frame_count}"
            )

            print(
                f">>> Open EAR     : {ear:.3f}"
            )

            print(
                "=========================================="
            )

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
