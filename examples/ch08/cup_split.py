"""The cup again, now with a visual-only mesh and convex collision geoms. Render both groups."""
from pathlib import Path

import mujoco
from snapshot import snapshot, IMG_DIR

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "cup_split.xml"))
data = mujoco.MjData(model)

cup = model.body("cup").id
first = model.body_geomadr[cup]                      # index of the cup's first geom
for g in [first, first + 1]:                         # the mesh and the bottom cylinder
    print(f"geom {g}: type {mujoco.mjtGeom(model.geom_type[g]).name:15s} group {model.geom_group[g]}"
          f"  contype {model.geom_contype[g]}  conaffinity {model.geom_conaffinity[g]}")
print(f"cup: {model.body_geomnum[cup]} geoms, mass {model.body('cup').mass[0]:.3f} kg")

while data.time < 1.5:
    mujoco.mj_step(model, data)
print(f"ball height: {data.body('ball').xpos[2]:.3f} m  (cup floor at 0.01 m)")

option = mujoco.MjvOption()
for name, groups in [("cup_visual", [0, 1, 2]), ("cup_collision", [0, 1, 3])]:
    option.geomgroup[:] = 0
    option.geomgroup[groups] = 1                     # which geom groups are drawn
    snapshot(model, data, IMG_DIR / "ch08" / f"{name}.png", lookat=[0, 0, 0.06], distance=0.55,
             azimuth=120, elevation=-35, width=320, height=320, option=option)
