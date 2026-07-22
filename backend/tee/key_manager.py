import os

KEY_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "keys",
    "edge.key"
)

def get_device_key():
    with open(KEY_FILE, "r") as f:
        return f.read().strip()