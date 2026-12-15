"""Forward kinematics: where is the Panda's end-effector site, and how is it oriented?"""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
np.set_printoptions(precision=4, suppress=True)

# Change the joint angles, then ask MuJoCo to recompute positions (no physics step needed).
data.qpos[:7] = [0.3, -0.2, 0.0, -2.0, 0.0, 1.8, 0.8]
mujoco.mj_kinematics(model, data)

ee = data.site("ee")
print("site_xpos :", ee.xpos)                     # position in the world frame (m)
print("site_xmat :\n", ee.xmat.reshape(3, 3))     # rotation matrix, stored flat (9 numbers)

quat = np.zeros(4)
mujoco.mju_mat2Quat(quat, ee.xmat)                # matrix -> quaternion [w, x, y, z]
print("quat (from xmat)    :", quat)
print("quat (site_xquat)   :", ee.xquat)          # MuJoCo 4.1+: stored directly

# Which way is the gripper pointing? The site's z axis = 3rd column of the matrix.
print("gripper z axis      :", ee.xmat.reshape(3, 3)[:, 2])
