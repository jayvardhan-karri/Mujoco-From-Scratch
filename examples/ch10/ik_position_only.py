"""Position-only IK for the Panda, written out step by step (damped least squares)."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
site_id = model.site("ee").id
target = np.array([0.4, 0.3, 0.3])           # where we want the end-effector (m)
damping = 0.05                               # lambda: small = accurate, large = cautious
jacp = np.zeros((3, model.nv))

q = data.qpos.copy()                         # start from the current (home) configuration
for it in range(100):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)        # forward kinematics for this guess...
    mujoco.mj_comPos(model, data)            # ...plus what the Jacobian needs
    err = target - data.site_xpos[site_id]   # 3-vector: how far off are we?
    if it % 5 == 0 or np.linalg.norm(err) < 1e-4:
        print(f"iter {it:2d}  |error| = {np.linalg.norm(err) * 1000:8.3f} mm")
    if np.linalg.norm(err) < 1e-4:           # 0.1 mm is close enough
        break
    mujoco.mj_jacSite(model, data, jacp, None, site_id)   # jacr not needed: pass None
    J = jacp[:, :7]                          # only the 7 arm joints (not the fingers)
    # dq = J^T (J J^T + lambda^2 I)^-1 err   -- solve a 3x3 system instead of inverting
    dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), err)
    q[:7] += dq

np.set_printoptions(precision=3, suppress=True)
print("solution q =", q[:7])
print("site at    =", data.site_xpos[site_id].round(4), " target =", target)
