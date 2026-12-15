"""Render pictures of the three chapter-3 example models (used as figures in lessons 3.1-3.3).

Offscreen rendering is explained in lesson 4.6; you don't need to understand this script yet.
Run from the project root:  .venv/Scripts/python.exe examples/ch03/render_models.py
"""
from pathlib import Path

import mujoco
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch03"
OUT.mkdir(parents=True, exist_ok=True)


def render(xml_name, qpos, lookat, distance, png_name, elevation=-10.0):
    model = mujoco.MjModel.from_xml_path(str(HERE / xml_name))
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)           # compute positions for drawing (lesson 3.6)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = 90.0                        # look along +y, so x is to the right
    cam.elevation = elevation

    with mujoco.Renderer(model, height=360, width=480) as renderer:
        renderer.update_scene(data, camera=cam)
        Image.fromarray(renderer.render()).save(OUT / png_name)
    print("saved", png_name)


render("pendulum.xml", [0.6], lookat=[0, 0, 0.9], distance=3.2, png_name="pendulum.png")
render("double_pendulum.xml", [1.0, 0.8], lookat=[0, 0, 1.0], distance=3.2,
       png_name="double_pendulum.png")
render("falling_box.xml", [0, 0, 1, 0.9, 0.2, 0.35, 0.15], lookat=[0, 0, 0.6], distance=2.5,
       png_name="falling_box.png", elevation=-15.0)
