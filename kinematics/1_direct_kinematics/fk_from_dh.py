from so101_sim.robot import SO101
import numpy as np

robot = SO101()
pos = np.array([robot.model.body(i).pos for i in range(5)])

print(robot.model.body("base"))
