import os
import sys
import torch

# --------------------------------------------------
# PATHS
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Face-Anti-Spoofing-main")

CHECKPOINT = os.path.join(
    BASE_DIR,
    "pretrained",
    "Task2_last_checkpoint.pkl"
)

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from model_task2 import CNN_RNN


print("=" * 70)
print("TASK2 VIDEO ANTI-SPOOFING MODEL TEST")
print("=" * 70)

# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------
print("\nCheckpoint:")
print(CHECKPOINT)

if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(
        f"Checkpoint not found:\n{CHECKPOINT}"
    )

print("✅ Checkpoint exists")

# --------------------------------------------------
# DEVICE
# --------------------------------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", device)

# --------------------------------------------------
# LOAD CHECKPOINT
# --------------------------------------------------
print("\nLoading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)

print("Checkpoint type:", type(checkpoint))

print("\nCheckpoint keys:")
for key in checkpoint.keys():
    print("  ", key)

# --------------------------------------------------
# GET MODEL WEIGHTS
# --------------------------------------------------
if "model_state" not in checkpoint:
    raise RuntimeError(
        "model_state not found in checkpoint"
    )

state_dict = checkpoint["model_state"]

print("\n✅ Found model_state")
print("Number of tensors:", len(state_dict))

# --------------------------------------------------
# CREATE MODEL
# --------------------------------------------------
print("\nCreating CNN_RNN model...")

model = CNN_RNN()

model.to(device)

# --------------------------------------------------
# LOAD MODEL WEIGHTS
# --------------------------------------------------
print("Loading pretrained weights...")

model.load_state_dict(state_dict)

model.eval()

# --------------------------------------------------
# CHECKPOINT INFO
# --------------------------------------------------
print("\nCheckpoint information:")

if "epoch" in checkpoint:
    print("Epoch:", checkpoint["epoch"])

if "acc" in checkpoint:
    print("Accuracy:", checkpoint["acc"])

# --------------------------------------------------
# SUCCESS
# --------------------------------------------------
print("\n" + "=" * 70)
print("✅ MODEL LOADED SUCCESSFULLY")
print("=" * 70)

print("\nModel:")
print(model)

print("\n" + "=" * 70)
print("READY FOR 11-FRAME VIDEO INFERENCE")
print("=" * 70)