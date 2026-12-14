import numpy as np
from kinematics.forward_kinematics.fk import forward
import matplotlib.pyplot as plt

def jacobian_geometric(q, dh, T0, Tee) :
    """Compute the geometric jacobian from 3.1.3 Siciliano algorithm"""
    T, transforms = forward(q, dh, T0, Tee, keep_intermediate=True)
    J = np.empty((6, 5))
    pe = T[:3, -1]

    for j in range(5) :
        z = transforms[j][:3, 2]
        p = transforms[j][:3, -1]
        J[:3, j] = np.cross(z, pe-p)
        J[3:, j] = z

    return J


def temps_erreur(err) :
    """Trace l'evolution de l'erreur au cours du temps (N)"""
    y = err
    x = np.array([i for i, _ in enumerate(err)])
    plt.scatter(x, y)
    plt.show()


def vee_so3(S) :
    """Extrait le vecteur 3d d'une matrice antisymétrique 3x3"""
    return np.array([S[2,1], S[0,2], S[1,0]])


def jac_difference_finie(q, dh, T0, Tee, h=1e-5) :
    """Calcul la jocobienne par différence finie centrée"""
    J = np.zeros((6, 5))
    for j in range(5) :
        e = np.zeros(5)
        e[j] = 1
        T_d = forward(q + h*e, dh, T0, Tee)
        T_g = forward(q - h*e, dh, T0, Tee)

        # Jacobienne linéaire
        J[:3, j] = (T_d[:3, -1] - T_g[:3, -1]) / (2*h)

        # Jacobienne de rotation
        dR = T_d[:3, :3] @ np.transpose(T_g[:3, :3])
        S = (dR - np.transpose(dR)) / (4*h)
        omega = vee_so3(S)

        # Assemblage Jv et Jr
        J[3:, j] = omega
    return J


if __name__ == "__main__" :
    from so101_sim.robot import SO101
    from kinematics.forward_kinematics.fk import init_fk
    from kinematics.forward_kinematics.workspace import random_configuration
    import mujoco

    robot = SO101()
    dh, T0, Tee = init_fk(robot)

    N = 1000
    joint_range = robot.model.jnt_range
    rng = np.random.default_rng(42)
    q = random_configuration(N, joint_range, rng)

    # Init data
    data = mujoco.MjData(robot.model)
    
    # Init sortie
    jacp = np.zeros((3, robot.model.nv), dtype=np.float64)
    jacr = np.zeros((3, robot.model.nv), dtype=np.float64)
    site_id = robot.model.site("gripperframe").id

    err = np.zeros(N)
    for i in range(N) :
        data.qpos[robot._arm_qpos] = q[i]
        mujoco.mj_forward(robot.model, data)

        # Calcul de la jacobienne
        mujoco.mj_jacSite(robot.model, data, jacp, jacr, site_id)

        # Ne garder que les 5 liaisons {1,...,5}
        jac_mj = np.vstack((jacp[:, :-1], jacr[:, :-1]))

        # Erreur max
        J = jac_difference_finie(q[i], dh, T0, Tee)
        err[i] = np.max(np.abs(J - jac_mj))

    temps_erreur(err)