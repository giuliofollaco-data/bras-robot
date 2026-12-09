from so101_sim.robot import SO101
import numpy as np
import mujoco

robot = SO101()

mujoco.mj_resetData(robot.model, robot.data)
mujoco.mj_forward(robot.model, robot.data)

# id = 5
# print(
#     robot.data.xpos[id], "\n",
#     robot.data.xmat[id].reshape(3, 3), "\n",
#     robot.data.xquat[id], "\n \n",
#     robot.data.xanchor[id], "\n",
#     robot.data.xaxis[id]
# )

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

def extract_from_mj() :
    """extrait p_i, z_i pour la base, les liaisons, et l'end effector"""

    axes = []

    # Base
    s0 = robot.model.site("baseframe").id
    R0 = robot.data.site_xmat[s0].reshape(3, 3)
    axes.append((robot.data.site_xpos[s0], R0[:,2]))

    # Joints
    for joint_name in robot.joint_names :
        j_id = robot.model.joint(joint_name).id
        axes.append((robot.data.xanchor[j_id], robot.data.xaxis[j_id]))

    # End effector
    s_ee = robot.model.site("gripperframe").id
    R_gripper = robot.data.site_xmat[s_ee].reshape(3, 3)
    p_ee, z_ee = (robot.data.site_xpos[s_ee], R_gripper[:,2])

    return axes, (p_ee, z_ee)

def frame_calculation() :
    """calcule les reperes sous les conventions DH modifiées du SO101"""

    axes, _ = extract_from_mj()
    frame = []
    for i in range(5) :
        # Base (0) -> shoulder_pan (1) -> ... -> wrist_flex (4)
        (O, Q, x) = perpendiculaire_commune(axes[i][0], axes[i][1], axes[i+1][0], axes[i+1][1])
        frame.append((O, Q, x))

    # Wrist_roll (5)
    frame.append((Q, np.nan, x))

    return frame

def dh_table() :
    """calule la table dh sous les conventions modifées"""
    axes, (p_ee, z_ee) = extract_from_mj()
    frame = frame_calculation()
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

if __name__ == "__main__" :
    print(dh_table())