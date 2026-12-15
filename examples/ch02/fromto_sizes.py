"""Print the sizes MuJoCo computed for the geoms in fromto_demo.xml (lesson 2.3)."""
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)   # print 3 decimals

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "fromto_demo.xml"))

for name in ["capsule", "cylinder", "box"]:
    geom = model.geom(name)             # look a geom up by its name
    print(f"{name:9s} pos = {geom.pos}   size = {geom.size}")
