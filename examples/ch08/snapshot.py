"""Tiny helper used by the chapter 7 and 8 examples: render one PNG with a free camera.

examples/ch07/snapshot.py and examples/ch08/snapshot.py are identical copies.

It only uses ideas from lesson 4.6 (mujoco.Renderer) and 4.5 (MjvCamera).
"""
from pathlib import Path

import mujoco
from PIL import Image

IMG_DIR = Path(__file__).resolve().parents[2] / "site" / "img"


def snapshot(model, data, filename, lookat=(0, 0, 0), distance=3.0,
             azimuth=90.0, elevation=-30.0, width=640, height=480, option=None,
             orthographic=False):
    """Render `data` seen from a free camera and save it as a PNG. Returns the path."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    cam.orthographic = orthographic       # True: no perspective (good for top-down maps)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=cam, scene_option=option)
        pixels = renderer.render()
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path, optimize=True)
    return path
