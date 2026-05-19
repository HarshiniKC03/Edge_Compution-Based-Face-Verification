import numpy as np
import hashlib

# =========================================================
# GENERATE SECURE PROJECTION MATRIX
# =========================================================

def generate_projection_matrix(Kd, Ui,
                               output_dim=128,
                               input_dim=512):

    """
    Generates deterministic random projection matrix

    Parameters:
    ---------------------------------
    Kd : Device secret key
    Ui : User specific salt
    output_dim : projected dimension
    input_dim : original embedding dimension

    Returns:
    ---------------------------------
    P : Projection Matrix
    """

    # Combine keys
    seed_string = Kd + Ui

    # Create SHA256 hash
    hash_value = hashlib.sha256(
        seed_string.encode()
    ).hexdigest()

    # Convert hash -> integer seed
    seed = int(hash_value, 16) % (2**32)

    # Deterministic random generator
    rng = np.random.default_rng(seed)

    # Generate projection matrix
    P = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(output_dim, input_dim)
    )

    # Normalize rows
    row_norms = np.linalg.norm(
        P,
        axis=1,
        keepdims=True
    )

    P = P / row_norms

    return P

# =========================================================
# SAVE MATRIX
# =========================================================

def save_projection_matrix(P, filename):

    np.save(filename, P)

    print(f"✅ Projection matrix saved: {filename}")

# =========================================================
# LOAD MATRIX
# =========================================================

def load_projection_matrix(filename):

    P = np.load(filename)

    print(f"✅ Projection matrix loaded: {filename}")

    return P

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    # Device key
    Kd = "EDGE_DEVICE_SECRET"

    # User salt
    Ui = "USER_RANDOM_SALT"

    # Generate matrix
    P = generate_projection_matrix(
        Kd,
        Ui,
        output_dim=128,
        input_dim=512
    )

    # Print details
    print("\n===== MATRIX DETAILS =====")
    print("Shape :", P.shape)
    print("Datatype :", P.dtype)

    # Save matrix
    save_projection_matrix(
        P,
        "projection_matrix.npy"
    )

    # Load matrix
    loaded_P = load_projection_matrix(
        "projection_matrix.npy"
    )

    # Verify equality
    print("\n===== VERIFICATION =====")

    if np.array_equal(P, loaded_P):
        print("✅ Matrix verified successfully")
    else:
        print("❌ Matrix mismatch")