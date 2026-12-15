"""Figure for lesson 3.5: the double pendulum with each body frame drawn.

Run from the project root:  .venv/Scripts/python.exe examples/ch03/render_frames.py
"""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch03"

model = mujoco.MjModel.from_xml_path(str(HERE / "double_pendulum.xml"))
data = mujoco.MjData(model)
data.qpos[:] = [1.0, 0.8]
mujoco.mj_forward(model, data)

model.vis.scale.framelength = 1.5          # longer, thicker frame arrows (scaled by model size)
model.vis.scale.framewidth = 0.08
model.geom("upper_rod").rgba[3] = 0.5      # semi-transparent rods so the frames show
model.geom("lower_rod").rgba[3] = 0.5

option = mujoco.MjvOption()
option.frame = mujoco.mjtFrame.mjFRAME_BODY             # draw each body's frame (x red, y green, z blue)

cam = mujoco.MjvCamera()
cam.lookat[:] = [-0.5, 0, 1.2]
cam.distance = 2.0
cam.azimuth = 65.0
cam.elevation = -15.0

with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=cam, scene_option=option)
    Image.fromarray(renderer.render()).save(OUT / "frames.png")
print("saved frames.png")
