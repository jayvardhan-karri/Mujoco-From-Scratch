"""Compare six pendulums that differ in one joint attribute each (lesson 2.6)."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "joint_params.xml"))
data = mujoco.MjData(model)

names = [model.joint(j).name for j in range(model.njnt)]
print("angles in degrees")
print(" t (s) " + "".join(f"{n:>9s}" for n in names))

while data.time < 4.0:
    mujoco.mj_step(model, data)
    step = round(data.time / model.opt.timestep)
    if step % 250 == 0:                                   # every 0.5 s
        angles = np.degrees(data.qpos)                    # one hinge = one qpos each
        print(f"{data.time:5.1f}  " + "".join(f"{a:9.1f}" for a in angles))
