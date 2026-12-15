"""Five orientation attributes, one quaternion (lesson 2.5)."""
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "orientations.xml"))

for i in range(1, model.nbody):                 # skip body 0, the world
    print(f"{model.body(i).name:10s} body_quat = {model.body_quat[i]}")
