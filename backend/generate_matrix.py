import numpy as np

FEATURE_SIZE = 128

P = np.random.rand(FEATURE_SIZE, FEATURE_SIZE)

np.save("projection_matrix.npy", P)

print("128x128 projection matrix generated")