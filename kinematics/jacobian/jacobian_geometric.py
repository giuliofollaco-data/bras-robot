import numpy as np
from kinematics.forward_kinematics.fk import init_fk, forward

def jacobian_geometric(q, dh, T0, Tee) :
    """Compute the geometric jacobian from 3.1.3 Siciliano algorithm"""
    T, transforms = forward(q, dh, T0, Tee, keep_intermediate=True)
    J = np.empty((6, 5))
    pe = T[:3, -1]

    for j in range(5) :
        z = transforms[j][:3, 2]
        p = transforms[j][:3, -1]
        col = np.block([
            np.cross(z, pe-p),
            z
        ])
        J[:, j] = col

    return J


if __name__ == "__main__" :
    from so101_sim.robot import SO101

    robot = SO101()
    dh, T0, Tee = init_fk(robot)
    theta = np.pi/12
    q = np.array([theta for _ in range(5)])

    print(jacobian_geometric(q, dh, T0, Tee))