import numpy as np

# 128 x 512 (ArcFace)
P = np.random.randn(128, 512)

np.save("projection_matrix.npy", P)

print("✅ Projection matrix generated (128x512)")