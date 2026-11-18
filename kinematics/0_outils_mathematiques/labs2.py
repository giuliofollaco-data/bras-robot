from so101_sim.robot import SO101
from so101_sim.viewer import launch_viewer
import time

robot = SO101()
viewer = launch_viewer(robot.model, robot.data)
SLOW = 10

with viewer:
    robot.set_joint_targets([0, -0.2, 0.1, 0.8, 0])

    time.sleep(3)

    n_steps = 1000
    while viewer.is_running():
        start = time.time()
        with viewer.lock():
            robot.step()
        viewer.sync()

        time.sleep(max(0.0, SLOW * robot.timestep - (time.time() - start)))
