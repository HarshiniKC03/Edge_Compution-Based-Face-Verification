from cryptography.fernet import Fernet
import base64
import hashlib

from security.tee.key_manager import get_device_key


# =========================================================
# CREATE CIPHER
# =========================================================

def get_cipher():
    """
    Creates a Fernet cipher using the device secret key.
    """

    device_key = get_device_key()

    if not device_key:
        raise ValueError("Device key is missing")

    if isinstance(device_key, str):
        device_key = device_key.encode("utf-8")

    # SHA-256 → 32 bytes
    key = hashlib.sha256(device_key).digest()

    # Fernet requires URL-safe base64 encoded 32-byte key
    fernet_key = base64.urlsafe_b64encode(key)

    return Fernet(fernet_key)


# =========================================================
# ENCRYPT TEMPLATE
# =========================================================

def encrypt_template(template_bytes):
    """
    Encrypts template/embedding bytes.
    """

    if not isinstance(template_bytes, bytes):
        raise TypeError("template_bytes must be bytes")

    cipher = get_cipher()

    return cipher.encrypt(template_bytes)


# =========================================================
# DECRYPT TEMPLATE
# =========================================================

def decrypt_template(encrypted_bytes):
    """
    Decrypts encrypted template/embedding bytes.
    """

    if not isinstance(encrypted_bytes, bytes):
        raise TypeError("encrypted_bytes must be bytes")

    cipher = get_cipher()

    return cipher.decrypt(encrypted_bytes)