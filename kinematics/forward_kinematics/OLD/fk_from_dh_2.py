from so101_sim.robot import SO101
import numpy as np
import mujoco

def perpendiculaire_commune(p1, z1, p2, z2) :
    """calcule la perpendiculaire commune et son pied entre deux droite
    p1, p2 : array(3,)
    z1, z2 : array(3,) unitaire"""

    # Vérifier z1, z2 unitaires
    z1_norm = np.linalg.norm(z1)
    z2_norm = np.linalg.norm(z2)
    if not (np.isclose(z1_norm, 1.) and np.isclose(z2_norm, 1.)):
        raise ValueError(f"Axes non unitaires : {z1_norm}, {z2_norm}")

    eps = 1e-6
    u = np.cross(z1, z2)
    norm_u = np.linalg.norm(u)

    # Cas axes non parallèles
    if norm_u > eps :

        # Direction de la perpendiculaire commune
        x1 = u / norm_u

        # Pied de la perpendicualire
        A = np.array([
            [- z1 @ z1, z1 @ z2],
            [- z1 @ z2, z2 @ z2]
        ])
        b = np.array([(p1 - p2) @ z1, (p1-p2) @ z2])
        s, t = np.linalg.solve(A, b)
        P1 = p1 + s*z1
        Q2 = p2 + t*z2

    # Cas axes parallèles
    else :
        P1 = p1
        t = (P1 - p2) @ z2
        Q2 = p2 + t*z2
        v = Q2 - P1
        norm_v = np.linalg.norm(v)

        # Axes disticts
        if norm_v > eps :
            x1 = v / norm_v

        # Axes confondus
        else :
            if abs(z1[0]) < 0.9 :
                e = np.array([1, 0, 0])
            else :
                e = np.array([0, 1, 0])
            w = np.cross(z1, e)
            x1 = w / np.linalg.norm(w)

    return (P1, Q2, x1)

def extract_from_mj(robot) :
    """extrait p_i, z_i pour la base, les liaisons, et l'end effector"""

    axes = []

    # Base
    s0 = robot.model.site("baseframe").id
    R0 = robot.data.site_xmat[s0].reshape(3, 3).copy()
    axes.append((robot.data.site_xpos[s0].copy(), R0[:,2]))

    # Joints
    for joint_name in robot.joint_names :
        j_id = robot.model.joint(joint_name).id
        axes.append((robot.data.xanchor[j_id].copy(), robot.data.xaxis[j_id].copy()))

    # End effector
    s_ee = robot.model.site("gripperframe").id
    R_ee = robot.data.site_xmat[s_ee].reshape(3, 3).copy()
    p_ee = robot.data.site_xpos[s_ee].copy()

    return axes, p_ee, R_ee

def frame_calculation(axes) :
    """calcule les reperes sous les conventions DH modifiées du SO101"""

    frame = []
    for i in range(5) :
        # Base (0) -> shoulder_pan (1) -> ... -> wrist_flex (4)
        (O, Q, x) = perpendiculaire_commune(axes[i][0], axes[i][1], axes[i+1][0], axes[i+1][1])
        frame.append((O, Q, x))

    # Wrist_roll (5)
    frame.append((Q, np.nan, x))

    return frame

def dh_table(axes, frame) :
    """calule la table dh à q = 0 sous les conventions modifiées"""
    dh = []
    for i in range(5) :
        (O1, Q2, x1) = frame[i]
        (O2, _, x2) = frame[i+1]
        z1 = axes[i][1]
        z2 = axes[i+1][1]
        a = (Q2 - O1) @ x1
        alpha = np.atan2(np.cross(z1, z2) @ x1, z1 @ z2)
        d = (O2 - Q2) @ z2
        theta = np.atan2(np.cross(x1, x2) @ z2, x1 @ x2)
        dh.append((alpha, a, d, theta))
    return dh

def transformation_homogene(dh_row):
    """transformation homogène {i-1} -> {i} via une ligne de la table dh convention dh modifiée"""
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

def calcul_constante(axes, frame, p_ee, R_ee) :
    """Calcule Tworld->base et T5->ee"""

    # Transformation world -> base à q = 0
    (O0, x0, z0) = frame[0][0], frame[0][2], axes[0][1]
    R0 = np.stack((x0, np.cross(z0, x0), z0), axis=1)
    T0 = np.block([
        [R0, O0.reshape(3, 1)],
        [np.zeros((1, 3)), np.ones((1, 1))]
    ])

    # Transformation 5 -> end effector à q = 0
    T_ee_0 = np.block([
        [R_ee, p_ee.reshape(3, 1)],
        [np.zeros((1, 3)), np.ones((1, 1))]
    ])

    (O5, x5, z5) = frame[5][0], frame[5][2], axes[5][1]
    R5 = np.stack((x5, np.cross(z5, x5), z5), axis=1)
    R5_T = np.transpose(R5)
    T5_inv = np.block([
        [R5_T, -R5_T @ O5.reshape(3, 1)],
        [np.zeros((1, 3)), np.ones((1, 1))]
    ])

    T_ee = T5_inv @ T_ee_0

    return T0, T_ee

def forward(q, dh, T0, T_ee, keep_intermediate=False) :
    """configuration angulaire q =(q1, ..., qn) -> transformation homogène wolrd -> end effector
        keep_intermediate : retourner les repères des joints intermédiares {0, 1, ..., 5}"""

    n = len(dh)

    q = np.asarray(q, dtype=float)
    if q.shape != (n,) :
        raise ValueError(f"Paramètre angulaire incohérent : \n q : {q.shape} \n dh : {n}")

    if keep_intermediate :
        transforms = []

    # Initialisation : transformation world -> base
    T = T0.copy()
    if keep_intermediate :
        transforms.append(T)

    # FK sur les joints
    for i in range(n) :
        alpha, a, d, theta = dh[i]
        theta = theta + q[i]
        T = T @ transformation_homogene((alpha, a, d, theta))
        if keep_intermediate :
            transforms.append(T)

    # Transformation J5 -> end effector
    T = T @ T_ee

    if keep_intermediate :
        return T, transforms

    return T


if __name__ == "__main__" :

    robot = SO101()

    mujoco.mj_resetData(robot.model, robot.data) # type: ignore
    mujoco.mj_forward(robot.model, robot.data) # type: ignore

    axes, p_ee, R_ee = extract_from_mj(robot)
    frame = frame_calculation(axes)
    T0, T_ee = calcul_constante(axes, frame, p_ee, R_ee)
    dh = dh_table(axes, frame)

    angle = np.pi/12
    q = np.array([angle, angle, angle, angle, angle])
    T = forward(q, dh, T0, T_ee)

    print(T)