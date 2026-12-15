"""A control loop with a live picture: the passive viewer from lesson 4.2."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
data = mujoco.MjData(model)
CONTROL_EVERY = 10                     # 500 Hz physics, 50 Hz control

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        start = time.time()
        if step % CONTROL_EVERY == 0:
            target = 1.2 * np.sign(np.sin(0.5 * np.pi * data.time))   # square wave, period 4 s
            data.ctrl[0] = 40.0 * (target - data.qpos[0]) - 3.0 * data.qvel[0]
        mujoco.mj_step(model, data)
        step += 1
        viewer.sync()
        time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))   # real time (lesson 4.3)
print("viewer closed at t =", round(data.time, 2))
