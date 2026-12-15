"""Follow a site while the double pendulum swings (lesson 2.12)."""
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)

folder = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(folder / "double_pendulum_site.xml"))
data = mujoco.MjData(model)

plain = mujoco.MjModel.from_xml_path(str(folder / "double_pendulum.xml"))
print("total mass with site:", model.body_mass.sum(), " without:", plain.body_mass.sum())

mujoco.mj_forward(model, data)
print(f"t = {data.time:.2f} s   tip at {data.site('tip').xpos}")
while data.time < 1.0:
    mujoco.mj_step(model, data)
    if round(data.time / model.opt.timestep) % 125 == 0:       # every 0.25 s
        print(f"t = {data.time:.2f} s   tip at {data.site('tip').xpos}")
