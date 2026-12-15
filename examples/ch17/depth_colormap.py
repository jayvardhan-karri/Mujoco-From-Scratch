"""Depth (metres) -> colour picture, with a FIXED range so every frame of a video uses the same colours.

Writes site/img/ch17/depth_colormap.png: colour | linear depth | inverse depth.
"""
import matplotlib
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import Shots, label

TURBO = (matplotlib.colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def depth_to_rgb(depth, near=1.0, far=10.0, inverse=False):
    """Map depth to a 256-colour lookup table. Beyond `far` (e.g. sky) becomes black."""
    d = np.clip(depth, near, far)
    if inverse:                        # 1/d spends more colours on close things
        x = (1 / d - 1 / far) / (1 / near - 1 / far)
    else:
        x = (far - d) / (far - near)   # near = 1 (red), far = 0 (blue)
    img = TURBO[(x * 255).astype(np.uint8)]
    img[depth >= far] = 0
    return img


model, data = ds.load_world()
pilot = ds.Autopilot(model)
while data.time < 7.0:
    pilot.step(model, data)

no_ray = mujoco.MjvOption()
no_ray.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False   # decorations show up in depth too!
with Shots(model, height=240, width=320) as shots:
    rgb = shots.rgb(data, "chase")
    depth = shots.depth(data, "chase", no_ray)
print(f"depth: {depth.dtype}, min {depth.min():.2f} m, max {depth.max():.1f} m, "
      f"{(depth >= 10).mean():.0%} of pixels farther than 10 m")
row = np.hstack([label(rgb, "colour"), label(depth_to_rgb(depth), "depth 1-10 m"),
                 label(depth_to_rgb(depth, inverse=True), "inverse depth")])
mediapy.write_image(ds.IMG / "depth_colormap.png", row)
