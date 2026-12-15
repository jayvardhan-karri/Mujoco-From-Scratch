"""Why the damping matters: chase an unreachable target with and without it."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
site_id = model.site("ee").id
target = np.array([1.2, 0.0, 0.5])            # ~1.2 m away: the Panda cannot reach this
jacp = np.zeros((3, model.nv))

for damping in [0.0, 0.05]:
    q = model.key("home").qpos.copy()
    biggest_step = 0.0
    for it in range(50):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err = target - data.site_xpos[site_id]
        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        J = jacp[:, :7]
        if damping == 0.0:
            dq = np.linalg.pinv(J) @ err      # plain pseudo-inverse (no damping)
        else:
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), err)
        biggest_step = max(biggest_step, np.abs(dq).max())
        q[:7] += dq
    print(f"damping {damping:4.2f}: final |error| = {np.linalg.norm(err):.3f} m, "
          f"largest single joint step = {biggest_step:7.2f} rad")
