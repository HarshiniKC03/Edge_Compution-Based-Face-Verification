import hashlib
import hmac
import numpy as np

from projection import generate_projection_matrix


# =========================================================
# GENERATE SESSION KEY
# =========================================================

def generate_session_key(voter_id, user_salt, session_nonce):

    if not user_salt:
        raise ValueError("Missing user salt")

    if not session_nonce:
        raise ValueError("Missing session nonce")

    message = (
        voter_id.encode("utf-8") +
        session_nonce
    )

    session_key = hmac.new(
        user_salt.encode("utf-8"),
        message,
        hashlib.sha256
    ).digest()

    return session_key


# =========================================================
# GENERATE SESSION-SPECIFIC PROJECTION
# =========================================================

def generate_session_projection(
    device_key,
    user_salt,
    session_key,
    output_dim=128,
    input_dim=512
):

    context = (
        b"FACE_SESSION_PROJECTION" +
        device_key.encode("utf-8") +
        user_salt.encode("utf-8") +
        session_key
    )

    derived_key = hmac.new(
        device_key.encode("utf-8"),
        context,
        hashlib.sha256
    ).digest()

    return generate_projection_matrix(
        derived_key,
        output_dim=output_dim,
        input_dim=input_dim
    )


# =========================================================
# CREATE SESSION-SPECIFIC CANCELABLE TEMPLATE
# =========================================================

def create_cancelable_template(
    embedding,
    device_key,
    user_salt,
    session_key
):

    # -----------------------------------------------------
    # Convert embedding
    # -----------------------------------------------------

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    ).flatten()

    # -----------------------------------------------------
    # Check ArcFace dimension
    # -----------------------------------------------------

    if embedding.size != 512:
        raise ValueError(
            f"Expected 512D embedding, "
            f"got {embedding.size}D"
        )

    # -----------------------------------------------------
    # Normalize ArcFace embedding
    # -----------------------------------------------------

    norm = np.linalg.norm(embedding)

    if norm < 1e-8:
        raise ValueError("Invalid zero embedding")

    embedding /= norm

    # -----------------------------------------------------
    # Generate session-specific projection
    # -----------------------------------------------------

    P = generate_session_projection(
        device_key,
        user_salt,
        session_key,
        output_dim=128,
        input_dim=512
    )

    # -----------------------------------------------------
    # 512D → 128D
    # -----------------------------------------------------

    transformed = np.dot(
        P,
        embedding
    ).astype(np.float32)

    # -----------------------------------------------------
    # Normalize transformed template
    # -----------------------------------------------------

    transformed /= (
        np.linalg.norm(transformed) + 1e-8
    )

    return transformed