"""Let the pendulum swing and print its angle (lesson 2.6)."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
data = mujoco.MjData(model)
print(f"nq = {model.nq}, nv = {model.nv}")

while data.time < 2.0:
    mujoco.mj_step(model, data)
    step = round(data.time / model.opt.timestep)
    if step % 125 == 0:                                 # every 0.25 s
        angle = np.degrees(data.qpos[0])                # qpos is in radians
        print(f"t = {data.time:4.2f} s   angle = {angle:6.1f} deg")
