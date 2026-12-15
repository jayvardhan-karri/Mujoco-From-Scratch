"""Body positions: relative to the parent (model) vs. in the world (data). Lesson 2.4."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "chain3.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)       # compute world positions without advancing time

print("number of bodies:", model.nbody)
for i in range(model.nbody):
    name = model.body(i).name
    parent = model.body(model.body_parentid[i]).name
    print(f"body {i} {name:6s} parent={parent:6s} "
          f"pos in parent={model.body_pos[i]}  pos in world={data.xpos[i]}")
