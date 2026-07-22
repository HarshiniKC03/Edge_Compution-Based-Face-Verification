import sqlite3
import pickle
import numpy as np
from tee.crypto import decrypt_template

from tee.key_manager import get_device_key
from cancelable_transform import create_cancelable_template


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def secure_verify(
        embedding,
        connect_db
):
    """
    Simulated Trusted Execution Environment

    Only this file is allowed to:
        • Read the device key
        • Generate cancelable templates
        • Compare templates
    """
    print("\n========== TEE ==========")
    print("Secure Engine Started")
    print("Reading Device Key...")
    DEVICE_KEY = get_device_key()
    print(DEVICE_KEY)
    print("Device Key Loaded Successfully")
    embedding = embedding.astype(np.float32)
    embedding /= np.linalg.norm(embedding)

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            voter_id,
            name,
            template,
            user_salt
        FROM voters
        WHERE registered=1
    """)

    users = cursor.fetchall()
    conn.close()

    best_score = -1
    best_match = None
    for voter_id, name, db_blob, user_salt in users:
     # Generate query template
       query_template = create_cancelable_template(
        embedding,
        DEVICE_KEY,
        user_salt
        ).astype(np.float32)

    # Decrypt stored template
       decrypted_blob = decrypt_template(db_blob)
       stored_template = pickle.loads(decrypted_blob).astype(np.float32)
    # Normalize
       query_template /= np.linalg.norm(query_template)
       stored_template /= np.linalg.norm(stored_template)

       score = cosine_similarity(
        query_template,
        stored_template
        )

       if score > best_score:
         best_score = score
         best_match = (voter_id, name)

    THRESHOLD = 0.72
    if best_match is None or best_score < THRESHOLD:
      print("Verification Failed")
      print("Best Score:", best_score)

      return {
        "success": False,
        "score": float(best_score),
        "name": "",
        "voter_id": ""
    }

    print("\n========== TEE MATCH ==========")
    print("Matched User :", best_match[1])
    print("Voter ID     :", best_match[0])
    print("Score        :", best_score)
    print("===============================\n")
    return {
    "success": True,
    "score": float(best_score),
    "name": best_match[1],
    "voter_id": best_match[0]
}