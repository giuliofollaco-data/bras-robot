from so101_sim.robot import SO101
from so101_sim.reach_env import TARGET_LOW, TARGET_HIGH
import numpy as np

robot = SO101()

n_steps = 200
N = 10
robot.set_joint_targets([0, -1, 1, 0.8, 0])
for _ in range(N):
    print(f" Position angulaire : {robot.qpos()}")
    print(f" Vitesse angulaire : {robot.qvel()}")
    print(f" Position cartésienne : {robot.gripper_position()}")
    print("\n")
    robot.step(n_steps // N)


print(f"Limites cartésiennes : {TARGET_LOW, TARGET_HIGH}")
