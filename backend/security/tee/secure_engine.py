import sqlite3
import pickle
import numpy as np
import os

from security.tee.crypto import decrypt_template
from security.tee.key_manager import get_device_key

from cancelable_transform import (
    create_cancelable_template,
    generate_session_key
)


# =========================================================
# COSINE SIMILARITY
# =========================================================

def cosine_similarity(a, b):

    a = np.asarray(
        a,
        dtype=np.float32
    )

    b = np.asarray(
        b,
        dtype=np.float32
    )

    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm < 1e-8 or b_norm < 1e-8:
        return 0.0

    a = a / a_norm
    b = b / b_norm

    return float(np.dot(a, b))


# =========================================================
# SECURE VERIFICATION
# =========================================================

def secure_verify(
    embedding,
    connect_db
):

    print("\n========== TEE ==========")
    print("Secure Engine Started")
    print("Reading Device Key...")

    # -----------------------------------------------------
    # DEVICE KEY
    # -----------------------------------------------------

    DEVICE_KEY = get_device_key()

    print("Device Key Loaded Successfully")

    # -----------------------------------------------------
    # CURRENT FACE EMBEDDING
    # -----------------------------------------------------

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    )

    if embedding.size != 512:

        print(
            "Invalid embedding dimension:",
            embedding.size
        )

        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    embedding = embedding.reshape(512)

    embedding_norm = np.linalg.norm(
        embedding
    )

    if embedding_norm < 1e-8:

        print("Invalid face embedding")

        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    embedding /= embedding_norm

    # =====================================================
    # ONE NONCE FOR THIS VERIFICATION SESSION
    # =====================================================

    session_nonce = os.urandom(32)

    print(
        "Session-specific transformation : ACTIVE"
    )

    # =====================================================
    # DATABASE
    # =====================================================

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            voter_id,
            name,
            template,
            user_salt
        FROM voters
        WHERE registered = 1
    """)

    users = cursor.fetchall()

    conn.close()

    # =====================================================
    # NO USERS
    # =====================================================

    if not users:

        print("No registered users found")

        return {
            "success": False,
            "score": 0.0,
            "name": "",
            "voter_id": ""
        }

    # =====================================================
    # BEST MATCH
    # =====================================================

    best_score = -1.0
    best_match = None

    # =====================================================
    # CHECK EACH USER
    # =====================================================

    for voter_id, name, db_blob, user_salt in users:

        try:

            # ------------------------------------------------
            # CHECK SALT
            # ------------------------------------------------

            if not user_salt:
                print(
                    f"Skipping {voter_id}: missing salt"
                )
                continue

            # ------------------------------------------------
            # GENERATE SESSION KEY
            # ------------------------------------------------

            session_key = generate_session_key(
                voter_id,
                user_salt,
                session_nonce
            )

            # ------------------------------------------------
            # QUERY TEMPLATE
            # ------------------------------------------------

            query_template = create_cancelable_template(
                embedding,
                DEVICE_KEY,
                user_salt,
                session_key
            )

            # ------------------------------------------------
            # DECRYPT STORED TEMPLATE
            # ------------------------------------------------

            decrypted_blob = decrypt_template(
                db_blob
            )

            # ------------------------------------------------
            # LOAD STORED EMBEDDING
            # ------------------------------------------------

            stored_embedding = pickle.loads(
                decrypted_blob
            )

            stored_embedding = np.asarray(
                stored_embedding,
                dtype=np.float32
            )

            if stored_embedding.size != 512:

                print(
                    f"Skipping {voter_id}: "
                    f"stored embedding is "
                    f"{stored_embedding.size}D"
                )

                continue

            stored_embedding = (
                stored_embedding.reshape(512)
            )

            stored_norm = np.linalg.norm(
                stored_embedding
            )

            if stored_norm < 1e-8:

                print(
                    f"Skipping {voter_id}: "
                    "invalid stored embedding"
                )

                continue

            stored_embedding /= stored_norm

            # ------------------------------------------------
            # TRANSFORM STORED REFERENCE
            # USING SAME SESSION KEY
            # ------------------------------------------------

            stored_template = create_cancelable_template(
                stored_embedding,
                DEVICE_KEY,
                user_salt,
                session_key
            )

            # ------------------------------------------------
            # COMPARE
            # ------------------------------------------------

            score = cosine_similarity(
                query_template,
                stored_template
            )

            print(
                f"Candidate: {name} | "
                f"Score: {score:.4f}"
            )

            # ------------------------------------------------
            # UPDATE BEST MATCH
            # ------------------------------------------------

            if score > best_score:

                best_score = score

                best_match = (
                    voter_id,
                    name
                )

        except Exception as e:

            print(
                f"Verification error for "
                f"{voter_id}: {e}"
            )

    # =====================================================
    # THRESHOLD
    # =====================================================

    THRESHOLD = 0.72

    # =====================================================
    # VERIFICATION FAILED
    # =====================================================

    if (
        best_match is None
        or best_score < THRESHOLD
    ):

        print("\nVerification Failed")
        print(
            "Best Score:",
            best_score
        )

        return {
            "success": False,
            "score": float(
                max(best_score, 0.0)
            ),
            "name": "",
            "voter_id": ""
        }

    # =====================================================
    # VERIFICATION SUCCESS
    # =====================================================

    print(
        "\n========== TEE MATCH =========="
    )

    print(
        "Matched User :",
        best_match[1]
    )

    print(
        "Voter ID     :",
        best_match[0]
    )

    print(
        "Score        :",
        round(best_score, 4)
    )

    print(
        "Session-specific transformation : ACTIVE"
    )

    print(
        "================================\n"
    )

    return {
        "success": True,
        "score": float(best_score),
        "name": best_match[1],
        "voter_id": best_match[0]
    }