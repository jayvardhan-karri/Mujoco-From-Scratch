"""Segmentation images: which object is visible in each pixel?"""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "segmentation.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

with mujoco.Renderer(model, 240, 320) as renderer:
    renderer.update_scene(data, camera="overview")
    rgb = renderer.render()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="overview")
    seg = renderer.render()

print("seg:", seg.shape, seg.dtype)
obj_ids, obj_types = seg[:, :, 0], seg[:, :, 1]

# Every distinct (id, type) pair that appears, with its name and pixel count.
pairs, counts = np.unique(seg.reshape(-1, 2), axis=0, return_counts=True)
for (obj_id, obj_type), n in zip(pairs, counts):
    if obj_id == -1:
        print(f"  id -1  (background)          {n:6d} px")
    else:
        kind = mujoco.mjtObj(obj_type).name          # e.g. mjOBJ_GEOM
        name = mujoco.mj_id2name(model, obj_type, obj_id)
        print(f"  id {obj_id:2d}  {kind:<10} {name:<14} {n:6d} px")

# A boolean mask: True where the ball geom is visible.
ball_id = model.geom("ball").id
ball_mask = (obj_types == mujoco.mjtObj.mjOBJ_GEOM) & (obj_ids == ball_id)
rows, cols = np.nonzero(ball_mask)
print(f"ball: {ball_mask.sum()} pixels, centre at row {rows.mean():.0f}, column {cols.mean():.0f}")

# Picture: colour image | one random colour per geom | ball mask.
rng = np.random.default_rng(0)
palette = rng.integers(40, 255, size=(model.ngeom + 1, 3), dtype=np.uint8)
palette[-1] = 0                                     # index -1 (background) -> black
colored = palette[obj_ids]
mask_img = np.repeat(ball_mask[:, :, None] * 255, 3, axis=2).astype(np.uint8)
Image.fromarray(np.hstack([rgb, colored, mask_img])).save(OUT)
