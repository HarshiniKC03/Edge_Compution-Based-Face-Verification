import secrets
import hashlib


# =========================================================
# DEVICE SECRET
# =========================================================

DEVICE_SECRET = "EDGE_DEVICE_SECRET"


# =========================================================
# GENERATE DEVICE KEY
# =========================================================

def get_device_secret():

    if not DEVICE_SECRET:
        raise ValueError("Device secret is missing")

    return DEVICE_SECRET


# =========================================================
# GENERATE SESSION NONCE
# =========================================================

def generate_session_nonce():

    return secrets.token_bytes(32)


# =========================================================
# DERIVE SESSION KEY
# =========================================================

def derive_session_key(voter_id, user_salt, session_nonce):

    if not voter_id:
        raise ValueError("Missing voter ID")

    if not user_salt:
        raise ValueError("Missing user salt")

    if not session_nonce:
        raise ValueError("Missing session nonce")

    data = (
        DEVICE_SECRET.encode("utf-8") +
        user_salt.encode("utf-8") +
        voter_id.encode("utf-8") +
        session_nonce
    )

    return hashlib.sha256(data).digest()