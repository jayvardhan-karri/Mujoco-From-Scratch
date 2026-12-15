"""Watch the Panda cycle through poses in the passive viewer (close the window to stop)."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

HOME = model.key("home").qpos[:7].copy()
POSES = [(np.array([0.8, 0.4, 0.0, -1.8, 0.0, 2.2, 0.0]), 255),
         (np.array([0.8, 0.6, 0.0, -1.9, 0.0, 2.5, 0.0]), 0),
         (np.array([-0.8, 0.3, 0.0, -2.2, 0.0, 2.5, -1.5]), 0),
         (HOME, 255)]
SEGMENT_T = 2.0


def min_jerk(q_start, q_end, t, T):
    s = np.clip(t / T, 0.0, 1.0)
    return q_start + (q_end - q_start) * (10 * s**3 - 15 * s**4 + 6 * s**5)


with mujoco.viewer.launch_passive(model, data) as viewer:
    q_start, k, t0 = HOME, 0, data.time
    while viewer.is_running():
        step_start = time.time()
        q_goal, grip = POSES[k]
        data.ctrl[:7] = min_jerk(q_start, q_goal, data.time - t0, SEGMENT_T)
        data.ctrl[7] = grip
        mujoco.mj_step(model, data)
        if data.time - t0 > SEGMENT_T + 0.5:          # segment done (+0.5 s pause)
            q_start, k, t0 = q_goal, (k + 1) % len(POSES), data.time
        viewer.sync()
        # sleep so that simulated time runs at the speed of the wall clock
        time.sleep(max(0.0, model.opt.timestep - (time.time() - step_start)))
