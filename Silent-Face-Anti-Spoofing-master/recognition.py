import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceRecognizer:

    def __init__(self):

        print("Loading ArcFace...")

        self.model = FaceAnalysis(
          name="buffalo_l",
          allowed_modules=["detection", "recognition"],
          providers=["CPUExecutionProvider"]
        )

        self.model.prepare(
           ctx_id=0,
           det_size=(160,160)
        )

        print("ArcFace Loaded Successfully")


    def get_embedding(self, frame):

        """
        Detect face and return
        normalized embedding.
        """

        faces = self.model.get(frame)

        if len(faces) != 1:
            return None, None

        face = faces[0]

        embedding = face.embedding.astype(np.float32)

        embedding /= np.linalg.norm(embedding)

        return embedding, face


    @staticmethod
    def cosine_similarity(a, b):

        a = a.astype(np.float32)
        b = b.astype(np.float32)

        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)

        return float(np.dot(a, b))