"""Compute the end-effector Jacobian with mj_jacSite and check what it means: v = J @ qdot."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
np.set_printoptions(precision=3, suppress=True)
site_id = model.site("ee").id

jacp = np.zeros((3, model.nv))      # linear part:  3 rows (vx, vy, vz), one column per DoF
jacr = np.zeros((3, model.nv))      # angular part: 3 rows (wx, wy, wz)
mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
print("nv =", model.nv, " jacp shape:", jacp.shape)
print("jacp (arm columns):\n", jacp[:, :7])
print("jacr (arm columns):\n", jacr[:, :7])

# Column j answers: "if only joint j moves at 1 rad/s, how does the site move?"
# So for any joint velocity vector qdot:  site velocity = J @ qdot.
qdot = np.zeros(model.nv)
qdot[:7] = [0.1, -0.2, 0.0, 0.3, 0.0, -0.1, 0.5]
print("J @ qdot  (lin):", jacp @ qdot, " (ang):", jacr @ qdot)

# Compare with MuJoCo's own velocity computation for the site.
data.qvel[:] = qdot
mujoco.mj_forward(model, data)
vel6 = np.zeros(6)                  # [angular(3), linear(3)] in the WORLD frame (flg_local=0)
mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site_id, vel6, 0)
print("mj_objectVelocity (lin):", vel6[3:], " (ang):", vel6[:3])
