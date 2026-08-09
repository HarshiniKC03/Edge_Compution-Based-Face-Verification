import hashlib
import numpy as np


def generate_projection_matrix(
    key,
    output_dim=128,
    input_dim=512
):
    """
    Deterministic projection matrix.

    Same key  -> same matrix
    Different key -> different matrix
    """

    if isinstance(key, str):
        key = key.encode("utf-8")

    digest = hashlib.sha256(key).digest()

    seed = int.from_bytes(
        digest[:8],
        byteorder="big"
    )

    rng = np.random.default_rng(seed)

    P = rng.normal(
        0.0,
        1.0,
        size=(output_dim, input_dim)
    ).astype(np.float32)

    P /= (
        np.linalg.norm(
            P,
            axis=1,
            keepdims=True
        ) + 1e-8
    )

    return P