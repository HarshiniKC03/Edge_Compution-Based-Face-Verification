import cv2
import numpy as np


class FaceQuality:

    # ---------------- BLUR ---------------- #

    @staticmethod
    def blur(face, threshold=25):

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        score = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        if score < threshold:
            return False, "BLUR FACE"

        return True, "GOOD"

    # ---------------- BRIGHTNESS ---------------- #

    @staticmethod
    def brightness(face,
                   min_value=40,
                   max_value=220):

        hsv = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2HSV
        )

        brightness = hsv[:, :, 2].mean()

        if brightness < min_value:
            return False, "LOW LIGHT"

        if brightness > max_value:
            return False, "TOO BRIGHT"

        return True, "GOOD"

    # ---------------- CONTRAST ---------------- #

    @staticmethod
    def contrast(face,
                 threshold=30):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        value = gray.std()

        if value < threshold:
            return False, "LOW CONTRAST"

        return True, "GOOD"

    # ---------------- FACE SIZE ---------------- #

    @staticmethod
    def face_size(face,
                  min_width=100,
                  min_height=100):

        h, w = face.shape[:2]

        if w < min_width or h < min_height:
            return False, "MOVE CLOSER"

        return True, "GOOD"

    # ---------------- FACE CENTER ---------------- #

    @staticmethod
    def face_center(frame,
                    bbox,
                    tolerance=0.25):

        h, w = frame.shape[:2]

        x1, y1, x2, y2 = bbox

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        center_x = w // 2
        center_y = h // 2

        if abs(cx - center_x) > w * tolerance:
            return False, "CENTER YOUR FACE"

        if abs(cy - center_y) > h * tolerance:
            return False, "CENTER YOUR FACE"

        return True, "GOOD"

    # ---------------- SHARPNESS ---------------- #

    @staticmethod
    def sharpness(face,
                  threshold=20):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        gx = cv2.Sobel(gray,
                       cv2.CV_64F,
                       1,
                       0)

        gy = cv2.Sobel(gray,
                       cv2.CV_64F,
                       0,
                       1)

        magnitude = np.sqrt(gx**2 + gy**2)

        score = np.mean(magnitude)

        if score < threshold:
            return False, "LOW SHARPNESS"

        return True, "GOOD"

    # ---------------- MAIN QUALITY CHECK ---------------- #

    @staticmethod
    def is_good_face(face,
                     frame=None,
                     bbox=None):

        checks = [

            FaceQuality.blur(face),

            FaceQuality.brightness(face),

            FaceQuality.contrast(face),

            FaceQuality.face_size(face),

            FaceQuality.sharpness(face)

        ]

        if frame is not None and bbox is not None:

            checks.append(
                FaceQuality.face_center(
                    frame,
                    bbox
                )
            )

        for passed, message in checks:

            if not passed:
                return False, message

        return True, "GOOD"