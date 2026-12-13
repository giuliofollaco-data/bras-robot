import numpy as np
from kinematics.forward_kinematics.fk import init_fk, forward
import matplotlib.pyplot as plt

def random_configuration(N, joint_range, rng) :
    """Tire N configurations aléatoires à partir des limites angulaires de laisons pivot
        sortie : np.array(N, 5)"""

    config = np.empty((N, 5))
    for j, qrange in enumerate(joint_range[:-1,:]) :
        qmin, qmax = qrange[0], qrange[1]
        config[:, j] = rng.uniform(qmin, qmax, size=(N,))

    return config


def create_workspace(config, dh, T0, Tee) :
    """Renvoie la fk de N configurations agulaires aléatoires"""

    workspace = np.empty((N, 3))
    for i in range(N) :

        # Forward
        T = forward(config[i], dh, T0, Tee)

        # p(x,y,z) et xee pour tester une contrainte d'orientation
        p = T[:3, 3]

        workspace[i, :] = p

    return workspace


def scatter_workspace(workspace) :
    """Trace le workspace en 3D via scatter"""
    x, y, z = workspace[:, 0], workspace[:, 1], workspace[:, 2]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Tracé des points (colorés selon l'altitude Z)
    nuage = ax.scatter(x, y, z, c='orange', s=10, alpha=0.8)

    ax.set_aspect('equal')
    ax.set_xlabel('x0')
    ax.set_ylabel('y0')
    ax.set_zlabel('z0')
    ax.set_title('Reachable workspace')
    plt.show()


if __name__ == "__main__" :
    from so101_sim.robot import SO101

    # Initialisation
    robot = SO101()
    joint_range = robot.model.jnt_range
    rng = np.random.default_rng(42)
    dh, T0, Tee = init_fk(robot)
    N = 50_000

    # Graphique matplotlib
    config = random_configuration(N, joint_range, rng)
    workspace = create_workspace(config, dh, T0, Tee)
    scatter_workspace(workspace)