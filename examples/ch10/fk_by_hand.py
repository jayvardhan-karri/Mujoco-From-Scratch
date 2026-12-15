"""Forward kinematics by hand: chain the body transforms and compare with MuJoCo."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
q = np.array([0.3, -0.2, 0.0, -2.0, 0.0, 1.8, 0.8])


def quat_to_mat(quat):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


p = np.zeros(3)          # position of the current frame in the world
R = np.eye(3)            # orientation of the current frame in the world
chain = ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"]
for i, name in enumerate(chain):
    body = model.body(name)
    p = p + R @ body.pos                 # move to the child's origin (offset from the XML)
    R = R @ quat_to_mat(body.quat)       # apply the child's fixed rotation (from the XML)
    if 1 <= i <= 7:                      # link1..link7 each have a hinge about their own z
        R = R @ rot_z(q[i - 1])          # ...which rotates by the joint angle
site = model.site("ee")
p_ee = p + R @ site.pos                  # finally, the site offset inside the hand body

data.qpos[:7] = q
mujoco.mj_kinematics(model, data)
print("by hand :", p_ee.round(6))
print("MuJoCo  :", data.site("ee").xpos.round(6))
print("orientation matches:", np.allclose(R, data.site("ee").xmat.reshape(3, 3)))
