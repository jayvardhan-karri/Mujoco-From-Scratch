from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
data = mujoco.MjData(model)


def period(start_angle, duration=12.0):
    """Release the pendulum from rest at start_angle; return its measured period in seconds."""
    mujoco.mj_resetData(model, data)
    data.qpos[0] = start_angle
    n_steps = round(duration / model.opt.timestep)
    t = np.zeros(n_steps)
    w = np.zeros(n_steps)
    for i in range(n_steps):
        t[i] = data.time                  # time BEFORE the step...
        w[i] = data.qvel[0]               # ...matches the velocity before the step
        mujoco.mj_step(model, data)
    # The velocity changes sign at each end of the swing: twice per period
    flips = np.where(np.sign(w[1:]) != np.sign(w[:-1]))[0]
    flip_times = t[flips[1:]]             # skip the very first entry (w starts at exactly 0)
    return 2 * np.mean(np.diff(flip_times))


for angle in (0.1, 1.0, 2.0, 3.0):
    print(f"start {angle:.1f} rad: period {period(angle):.3f} s")
