import numpy as np
import matplotlib.pyplot as plt

def homo_trans(dh_row):
    """transformation homogène {i-1} -> {i} via une ligne de la table dh
    convention dh modifée"""
    alpha = dh_row[0]
    a = dh_row[1]
    d = dh_row[2]
    theta = dh_row[3]
    result = np.array([
        [np.cos(theta), -np.sin(theta), 0, a],
        [np.sin(theta)*np.cos(alpha), np.cos(theta)*np.cos(alpha), -np.sin(alpha), -np.sin(alpha)*d],
        [np.sin(theta)*np.sin(alpha), np.cos(theta)*np.sin(alpha), np.cos(alpha), np.cos(alpha)*d],
        [0, 0, 0, 1]
    ])
    return result


def fk(dh, af=0.0):
    """Transformation homogène base -> end effector à partir de la table DH.
    af : translation finale selon l'axe x du dernier repère jusqu'à l'end effector.
    """
    n = dh[:, 0].size
    T = np.eye(4)
    for i in range(n):
        T = T @ homo_trans(dh[i])
    if af != 0.0:
        T = T @ homo_trans([0, af, 0, 0])
    return T


def plot_arm(dh, af=0.0):
    """Trace la configuration 3D du bras robot à partir de sa table DH et de af."""
    n = dh[:, 0].size
    points = [np.zeros(3)]

    T = np.eye(4)
    for i in range(n):
        T = T @ homo_trans(dh[i])
        points.append(T[:3, 3].copy())

    if af != 0.0:
        T_ee = fk(dh, af=af)
        points.append(T_ee[:3, 3].copy())

    pts = np.array(points)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", linewidth=2, markersize=6, label="Bras")
    ax.scatter(*pts[0], color="green", s=80, marker="s", label="Base")
    ax.scatter(*pts[-1], color="red", s=100, marker="*", label="End effector")

    # Repère orthonormé pour éviter les distorsions d'échelle
    max_range = np.ptp(pts, axis=0).max() / 2.0
    max_range = max(max_range, 0.5)
    mid = pts.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    ax.set_box_aspect([1, 1, 1])

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Cinématique directe du bras")
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    dh = np.array([
        [np.pi/2, 0, 0, 2*np.pi/3],
        [0, 1, 0, -np.pi/3],
        [0, 1, 0, -np.pi/2]
    ])
    af = 1.0
    print(fk(dh, af=af))
    plot_arm(dh, af=af)