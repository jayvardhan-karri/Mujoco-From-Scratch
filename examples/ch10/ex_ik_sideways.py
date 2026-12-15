"""Exercise solution: IK with the gripper pointing horizontally along world +y."""
import mujoco
import numpy as np

from ik import solve_ik
from panda_utils import load_panda

model, data = load_panda()
# Rotate -90 deg about x: the site's z axis (0,0,1) is carried onto world +y (0,1,0).
quat = np.zeros(4)
mujoco.mju_axisAngle2Quat(quat, np.array([1.0, 0, 0]), -np.pi / 2)
target = np.array([0.3, 0.45, 0.4])

q, err = solve_ik(model, data, "ee", target, quat, q_posture=model.key("home").qpos[:7])
data.qpos[:7] = q
mujoco.mj_kinematics(model, data)
print("target quat    :", quat.round(4))
print("residual error :", round(err, 6))
print("site position  :", data.site("ee").xpos.round(4))
print("site z axis    :", data.site("ee").xmat.reshape(3, 3)[:, 2].round(4))
