"""Load the PNG heightfield, measure heights with rays, render it."""
import shutil
from pathlib import Path

import mujoco
import numpy as np
from snapshot import snapshot, IMG_DIR

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "hfield_png.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("nrow x ncol:", model.hfield_nrow[0], "x", model.hfield_ncol[0], " size:", model.hfield_size[0])


def ground_height(x, y):
    """Cast a ray straight down from 10 m and return the height where it hits."""
    geom_id = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, np.array([x, y, 10.0]), np.array([0, 0, -1.0]),
                         None, 1, -1, geom_id)
    return 10.0 - dist


for name, (x, y) in {"crater centre": (2, 2), "crater rim": (2, 3.2),
                     "ridge": (-2.5, -1), "origin": (0, 0)}.items():
    print(f"{name:14s} x={x:+.1f} y={y:+.1f}  height {ground_height(x, y):.2f} m")

shutil.copy(HERE / "assets" / "terrain.png", IMG_DIR / "ch08" / "terrain_png.png")
snapshot(model, data, IMG_DIR / "ch08" / "hfield_png.png", lookat=[0, 0, 0.3], distance=13,
         azimuth=90, elevation=-40)
