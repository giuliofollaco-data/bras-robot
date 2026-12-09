import numpy as np
import mujoco
import math

rng = np.random.default_rng()


def rodrigues(theta, axis):
    """
    (angle, axe) -> matrice de rotation
    axe : norme 1
    """
    U = antisym(axis)
    if not math.isclose(np.linalg.norm(axis), 1.0):
        raise ValueError(f"Vecteur non unitaire")

    return np.eye(3) + np.sin(theta) * U + (1 - np.cos(theta)) * (U @ U)


def antisym(omega):
    """vecteur -> matrice antisymétrique associé au produit vectoriel à gauche"""
    x = omega[0]
    y = omega[1]
    z = omega[2]

    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rodrigues_mj(theta, axis):
    """Rodrigues calculé par mujoco"""
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, theta)
    R9 = np.zeros(9)
    mujoco.mju_quat2Mat(R9, q)

    return R9.reshape(3, 3)


def test_rodrigues():
    v = rng.standard_normal(3)
    u = v / np.linalg.norm(v)
    theta = np.pi * (2 * np.random.random() - 1)
    R = rodrigues(theta, u)
    R_mj = rodrigues_mj(theta, u)

    return np.sum((R - R_mj) ** 2)


if __name__ == "__main__":
    N = 1000
    error = []
    for _ in range(N):
        error.append(test_rodrigues())
    mean_squared_error = np.mean(error)
    print(mean_squared_error)
