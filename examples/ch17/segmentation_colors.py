"""Segmentation -> colours you choose: one stable colour per BODY, plus an overlay on the photo.

Writes site/img/ch17/segmentation_colors.png and prints what fills the picture.
"""
import matplotlib
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import Shots, label

model, data = ds.load_world()
pilot = ds.Autopilot(model)
while data.time < 7.0:
    pilot.step(model, data)

no_ray = mujoco.MjvOption()
no_ray.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
with Shots(model, height=240, width=320) as shots:
    rgb = shots.rgb(data, "chase")
    seg = shots.segmentation(data, "chase", no_ray)
ids, types = seg[:, :, 0], seg[:, :, 1]

# Every pixel that shows a geom gets the id of the geom's BODY, so the whole drone is one object.
is_geom = types == mujoco.mjtObj.mjOBJ_GEOM
body = np.where(is_geom, model.geom_bodyid[np.where(is_geom, ids, 0)], -1)
# The world body (id 0) holds floor, pad and pillars: give those their own geom-based colour.
key = np.where(body == 0, 1000 + ids, body)
key[~is_geom] = -1

TAB10 = (matplotlib.colormaps["tab10"].colors * np.array(255)).astype(np.uint8)
palette = {k: TAB10[i % 10] for i, k in enumerate(np.unique(key)) if k >= 0}   # same order every run
palette[1000 + model.geom("floor").id] = np.array([90, 90, 90])               # floor: plain grey
palette[model.body("quad").id] = np.array([0, 230, 255])                     # drone: bright cyan
colours = np.zeros_like(rgb)
for k, c in palette.items():
    colours[key == k] = c
overlay = np.where((key == model.body("quad").id)[..., None],
                   (0.5 * rgb + 0.5 * colours).astype(np.uint8), rgb)

for k in sorted(palette):
    name = model.body(k).name if k < 1000 else model.geom(k - 1000).name or f"geom {k - 1000}"
    print(f"{name:10s} {np.mean(key == k):6.1%} of the image")
print(f"{'(sky)':10s} {np.mean(key == -1):6.1%}")
mediapy.write_image(ds.IMG / "segmentation_colors.png",
                    np.hstack([label(rgb, "colour"), label(colours, "one colour per body"),
                               label(overlay, "drone mask on photo")]))
