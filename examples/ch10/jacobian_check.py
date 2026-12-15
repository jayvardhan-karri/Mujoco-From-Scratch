"""Verify mj_jacSite numerically: nudge each joint a tiny bit and watch the site move."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
site_id = model.site("ee").id
data.qpos[:7] = [0.3, -0.2, 0.4, -2.0, 0.5, 1.8, 0.8]     # some non-special pose
mujoco.mj_kinematics(model, data)
mujoco.mj_comPos(model, data)                  # mj_jac* also needs this (mj_forward does both)

jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

q0 = data.qpos.copy()
p0 = data.site_xpos[site_id].copy()
quat0 = data.site_xquat[site_id].copy()
eps = 1e-6
jacp_fd, jacr_fd = np.zeros((3, 7)), np.zeros((3, 7))
for j in range(7):
    data.qpos[:] = q0
    data.qpos[j] += eps                               # nudge joint j
    mujoco.mj_kinematics(model, data)
    jacp_fd[:, j] = (data.site_xpos[site_id] - p0) / eps
    # orientation change: dq = q_new * conj(q_old), turned into a rotation vector (world frame)
    conj0, dq, omega = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(conj0, quat0)
    mujoco.mju_mulQuat(dq, data.site_xquat[site_id], conj0)
    mujoco.mju_quat2Vel(omega, dq, eps)               # = rotation vector / eps
    jacr_fd[:, j] = omega

print("max |jacp - finite diff| =", np.abs(jacp[:, :7] - jacp_fd).max())
print("max |jacr - finite diff| =", np.abs(jacr[:, :7] - jacr_fd).max())
