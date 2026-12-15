"""Render the figures for lesson 5.6 (finger and biceps/triceps)."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch05"


def make_camera(lookat, distance, azimuth=90, elevation=0):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


# 1) The finger, curled by its fixed tendon (simulate until it settles).
model = mujoco.MjModel.from_xml_path(str(HERE / "finger.xml"))
data = mujoco.MjData(model)
data.ctrl[0] = 0.15
while data.time < 4.0:
    mujoco.mj_step(model, data)
with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=make_camera([0.05, 0, -0.03], 0.28))
    Image.fromarray(renderer.render()).save(IMG / "tendon_finger.png")

# 2) The elbow at 0 and 70 degrees (pose set directly, no simulation needed).
model = mujoco.MjModel.from_xml_path(str(HERE / "biceps.xml"))
data = mujoco.MjData(model)
panels = []
with mujoco.Renderer(model, height=360, width=320) as renderer:
    for degrees in [0, 70]:
        data.qpos[0] = np.radians(degrees)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=make_camera([0.05, 0, 0.72], 0.5))
        panels.append(renderer.render())
Image.fromarray(np.hstack(panels)).save(IMG / "tendon_biceps.png")
print("saved tendon_finger.png and tendon_biceps.png")
