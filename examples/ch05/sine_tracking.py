"""A control loop: compute a command every step, then step the physics."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "two_link_arm.xml"))
data = mujoco.MjData(model)
kp, kd = 60.0, 4.0

worst = 0.0
while data.time < 4.0:
    # --- 1. read the state -------------------------------------------------
    q, qdot = data.qpos.copy(), data.qvel.copy()
    # --- 2. decide what we want ---------------------------------------------
    target = np.array([0.5 * np.sin(2 * np.pi * 0.5 * data.time), 0.8])
    # --- 3. compute and write the command -----------------------------------
    data.ctrl[:] = kp * (target - q) - kd * qdot + data.qfrc_bias
    # --- 4. advance the physics ---------------------------------------------
    mujoco.mj_step(model, data)
    if data.time > 1.0:                               # ignore the start-up transient
        worst = max(worst, np.abs(target - data.qpos).max())

print(f"t = {data.time:.2f} s, q = {np.round(data.qpos, 3)}")
print(f"worst tracking error after 1 s: {worst:.4f} rad")
