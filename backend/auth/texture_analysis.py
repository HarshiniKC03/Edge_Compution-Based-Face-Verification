import cv2
import numpy as np
from skimage.feature import (
    local_binary_pattern,
    graycomatrix,
    graycoprops
)


class TextureAnalysis:

    def __init__(self):

        self.radius = 2
        self.points = 16

    def check(self, face):

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        gray = cv2.equalizeHist(gray)

        # ---------------- LBP ----------------

        lbp = local_binary_pattern(
            gray,
            self.points,
            self.radius,
            method="uniform"
        )

        hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, self.points + 3),
            range=(0, self.points + 2)
        )

        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-7)

        energy = np.sum(hist ** 2)

        entropy = -np.sum(hist * np.log2(hist + 1e-8))

        variance = np.var(hist)

        # ---------------- GLCM ----------------

        glcm = graycomatrix(
            gray,
            distances=[1],
            angles=[0],
            levels=256,
            symmetric=True,
            normed=True
        )

        contrast = graycoprops(glcm, 'contrast')[0, 0]

        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

        correlation = graycoprops(glcm, 'correlation')[0, 0]


        score = 0

        if entropy > 3.7:
            score += 1

        if energy < 0.095:
            score += 1

        if homogeneity < 0.85:
            score += 1

        if contrast > 90:
            score += 1

        if score >= 3:
            return True, "TEXTURE OK"

        return False, "PRINT / SCREEN DETECTED"