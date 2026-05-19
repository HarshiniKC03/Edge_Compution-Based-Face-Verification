import numpy as np
from projection import generate_projection_matrix

def create_cancelable_template(
    embedding,
    device_key,
    user_salt
):

    P = generate_projection_matrix(
        device_key,
        user_salt
    )

    embedding = embedding.reshape(512, 1)

    T = np.dot(P, embedding)

    T = T.flatten()

    T = T / np.linalg.norm(T)

    T = np.where(T > 0, 1, 0)

    return T.astype(np.uint8)