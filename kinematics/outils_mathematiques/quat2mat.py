import mujoco
from rodrigues import rodrigues
import numpy as np

rng = np.random.default_rng()


def quat2mat(w, x, y, z):
    """float quat -> R"""

    if not np.isclose(np.linalg.norm(np.array([w, x, y, z])), 1.0):
        raise ValueError(f"Quaternion non unitaire : {np.array([w, x, y, z])}")

    w = np.clip(w, -1.0, 1.0)
    theta = 2 * np.arccos(w)
    u = np.array([x, y, z])
    norm_u = np.linalg.norm(u)

    if np.isclose(norm_u, 0.0):
        return np.eye(3)
    else:
        axis = u / norm_u
        return rodrigues(theta, axis)


def generate_quat():
    u = rng.standard_normal(4)
    return u / np.linalg.norm(u)


if __name__ == "__main__":
    N = 10000
    error = []
    for i in range(N):
        # Generate random unit quaternion
        q = generate_quat()

        # Rotation calculated
        R = quat2mat(q[0], q[1], q[2], q[3])

        # Rotation from MuJoCo algorithm
        R9 = np.zeros(9)
        mujoco.mju_quat2Mat(R9, q)
        R_mj = R9.reshape(3, 3)

        # Error
        error.append(np.max(np.abs(R - R_mj)))
    error = np.array([error])
    print(f"Error : {np.max(error)}")
