"""Render the figures for lesson 5.7: the four-bar linkage and the magnet gripper."""
import runpy
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch05"


def camera(lookat, distance, azimuth=90, elevation=-10):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


# Four-bar: three snapshots while the crank turns.
model = mujoco.MjModel.from_xml_path(str(HERE / "fourbar.xml"))
data = mujoco.MjData(model)
data.ctrl[0] = np.pi
panels = []
with mujoco.Renderer(model, height=300, width=260) as renderer:
    for t_snap in [0.0, 0.6, 1.2]:
        while data.time < t_snap:
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera([0.15, 0, 0.58], 0.75, elevation=0))
        panels.append(renderer.render())
Image.fromarray(np.hstack(panels)).save(IMG / "fourbar.png")

# Magnet: run magnet_weld.py unchanged, but grab a picture at a few moments.
# (We wrap mujoco.mj_step so that it also renders when the time is right.)
snap_times = [0.5, 2.0, 3.5]
frames = []
real_step = mujoco.mj_step
renderer = None


def step_and_snap(m, d):
    global renderer
    real_step(m, d)
    if renderer is None:
        renderer = mujoco.Renderer(m, height=300, width=260)
    if snap_times and d.time >= snap_times[0] - 1e-9:
        snap_times.pop(0)
        renderer.update_scene(d, camera=camera([0.15, 0, 0.15], 0.8, elevation=-15))
        frames.append(renderer.render())


mujoco.mj_step = step_and_snap
runpy.run_path(str(HERE / "magnet_weld.py"))
mujoco.mj_step = real_step
renderer.close()
Image.fromarray(np.hstack(frames)).save(IMG / "magnet_weld.png")
print("saved fourbar.png and magnet_weld.png")
