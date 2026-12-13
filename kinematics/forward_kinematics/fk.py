import mujoco
import numpy as np


def _se3(R, p):
    """Construit une matrice homogène 4x4 dans SE(3) à partir de R (3x3) et p (3,)."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def perpendiculaire_commune(p1, z1, p2, z2):
    """Calcule la perpendiculaire commune et ses pieds (P1, Q2, x1) entre deux droites.
    p1, p2 : array(3,)
    z1, z2 : array(3,) unitaires
    """
    z1_norm = np.linalg.norm(z1)
    z2_norm = np.linalg.norm(z2)
    if not (np.isclose(z1_norm, 1.0) and np.isclose(z2_norm, 1.0)):
        raise ValueError(f"Axes non unitaires : {z1_norm}, {z2_norm}")

    eps = 1e-6
    u = np.cross(z1, z2)
    norm_u = np.linalg.norm(u)

    # Cas axes non parallèles
    if norm_u > eps:
        x1 = u / norm_u
        z1_dot_z2 = z1 @ z2
        A = np.array([
            [-1.0, z1_dot_z2],
            [-z1_dot_z2, 1.0],
        ])
        dp = p1 - p2
        b = np.array([dp @ z1, dp @ z2])
        s, t = np.linalg.solve(A, b)
        P1 = p1 + s * z1
        Q2 = p2 + t * z2

    # Cas axes parallèles
    else:
        P1 = p1
        t = (P1 - p2) @ z2
        Q2 = p2 + t * z2
        v = Q2 - P1
        norm_v = np.linalg.norm(v)

        # Axes distincts
        if norm_v > eps:
            x1 = v / norm_v
        # Axes confondus
        else:
            e = np.array([1.0, 0.0, 0.0]) if abs(z1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            w = np.cross(z1, e)
            x1 = w / np.linalg.norm(w)

    return P1, Q2, x1


def extract_from_mj(robot):
    """Extrait (p_i, z_i) à q = 0 pour la base, les articulations et l'effecteur, sans modifier robot.data."""
    data = mujoco.MjData(robot.model)  # type: ignore
    mujoco.mj_resetData(robot.model, data)  # type: ignore
    mujoco.mj_forward(robot.model, data)  # type: ignore

    axes = []

    # Base
    s0 = robot.model.site("baseframe").id
    R0 = data.site_xmat[s0].reshape(3, 3).copy()
    axes.append((data.site_xpos[s0].copy(), R0[:, 2].copy()))

    # Joints
    for joint_name in robot.joint_names:
        j_id = robot.model.joint(joint_name).id
        axes.append((data.xanchor[j_id].copy(), data.xaxis[j_id].copy()))

    # End effector
    s_ee = robot.model.site("gripperframe").id
    R_ee = data.site_xmat[s_ee].reshape(3, 3).copy()
    p_ee = data.site_xpos[s_ee].copy()

    return axes, p_ee, R_ee


def frame_calculation(axes):
    """Calcule les repères sous les conventions DH modifiées pour n articulations rotoïdes."""
    n = len(axes) - 1
    frame = []
    for i in range(n):
        O, Q, x = perpendiculaire_commune(axes[i][0], axes[i][1], axes[i + 1][0], axes[i + 1][1])
        frame.append((O, Q, x))

    # Dernier repère {n}
    frame.append((Q, np.nan, x))

    return frame


def dh_table(axes, frame):
    """Calcule la table DH modifiée à q = 0 : liste de tuples (alpha, a, d, theta)."""
    n = len(axes) - 1
    dh = []
    for i in range(n):
        O1, Q2, x1 = frame[i]
        O2, _, x2 = frame[i + 1]
        z1 = axes[i][1]
        z2 = axes[i + 1][1]
        a = (Q2 - O1) @ x1
        alpha = np.arctan2(np.cross(z1, z2) @ x1, z1 @ z2)
        d = (O2 - Q2) @ z2
        theta = np.arctan2(np.cross(x1, x2) @ z2, x1 @ x2)
        dh.append((alpha, a, d, theta))
    return dh


def transformation_homogene(dh_row):
    """Transformation homogène {i-1} -> {i} en convention DH modifiée."""
    alpha, a, d, theta = dh_row
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def calcul_constante(axes, frame, p_ee, R_ee):
    """Calcule les transformations constantes T_world->0 et T_n->ee à q = 0."""
    # Transformation world -> base {0}
    O0, x0, z0 = frame[0][0], frame[0][2], axes[0][1]
    R0 = np.stack((x0, np.cross(z0, x0), z0), axis=1)
    T0 = _se3(R0, O0)

    # Transformation {n} -> end effector
    T_ee_0 = _se3(R_ee, p_ee)

    On, xn, zn = frame[-1][0], frame[-1][2], axes[-1][1]
    Rn = np.stack((xn, np.cross(zn, xn), zn), axis=1)
    Rn_T = Rn.T
    Tn_inv = _se3(Rn_T, -Rn_T @ On)

    T_ee = Tn_inv @ T_ee_0

    return T0, T_ee


def init_fk(robot):
    """Initialise et retourne les paramètres constants de FK : (dh, T0, T_ee)."""
    axes, p_ee, R_ee = extract_from_mj(robot)
    frame = frame_calculation(axes)
    T0, T_ee = calcul_constante(axes, frame, p_ee, R_ee)
    dh = dh_table(axes, frame)
    return dh, T0, T_ee


def forward(q, dh, T0, T_ee, keep_intermediate=False):
    """Configuration angulaire q = (q1, ..., qn) -> transformation homogène world -> end effector.
    keep_intermediate : si True, retourne (T, transforms) avec transforms = [T_{world->0}, ..., T_{world->n}].
    """
    n = len(dh)
    q = np.asarray(q, dtype=float)
    if q.shape != (n,):
        raise ValueError(f"Paramètre angulaire incohérent : q.shape={q.shape}, attendu ({n},)")

    T = T0.copy()
    transforms = [T] if keep_intermediate else None

    for i in range(n):
        alpha, a, d, theta = dh[i]
        T = T @ transformation_homogene((alpha, a, d, theta + q[i]))
        if transforms is not None:
            transforms.append(T)

    T = T @ T_ee

    if transforms is not None:
        return T, transforms

    return T


if __name__ == "__main__":
    from so101_sim.robot import SO101

    robot = SO101()
    dh, T0, T_ee = init_fk(robot)

    angle = np.pi / 12
    q = np.array([angle, angle, angle, angle, angle])
    T = forward(q, dh, T0, T_ee)

    print(T)