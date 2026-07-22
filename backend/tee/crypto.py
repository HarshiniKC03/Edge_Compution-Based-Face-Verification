from cryptography.fernet import Fernet
import base64
import hashlib

from tee.key_manager import get_device_key


def get_cipher():
    """
    Create a 32-byte AES key from the device key.
    """
    device_key = get_device_key().encode()

    key = hashlib.sha256(device_key).digest()

    fernet_key = base64.urlsafe_b64encode(key)

    return Fernet(fernet_key)


def encrypt_template(template_bytes):
    cipher = get_cipher()
    return cipher.encrypt(template_bytes)


def decrypt_template(encrypted_bytes):
    cipher = get_cipher()
    return cipher.decrypt(encrypted_bytes)