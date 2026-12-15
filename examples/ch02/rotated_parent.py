"""Where does a child of a rotated body end up? (lesson 2.5)"""
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "rotated_parent.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)                 # compute world positions and orientations

for name in ["turntable", "tip"]:
    body_id = model.body(name).id
    print(f"{name:9s} pos in parent = {model.body_pos[body_id]}   pos in world = {data.xpos[body_id]}")
    print(f"{'':9s} quat in parent = {model.body_quat[body_id]}  quat in world = {data.xquat[body_id]}")
