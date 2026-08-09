import os


# =========================================================
# DEVICE KEY LOCATION
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

KEY_FILE = os.path.join(
    BASE_DIR,
    "security",
    "keys",
    "edge.key"
)


# =========================================================
# GET DEVICE KEY
# =========================================================

def get_device_key():

    if not os.path.exists(KEY_FILE):
        raise FileNotFoundError(
            f"Device key not found: {KEY_FILE}"
        )

    with open(KEY_FILE, "r", encoding="utf-8") as f:
        key = f.read().strip()

    if not key:
        raise ValueError("Device key is empty")

    return key