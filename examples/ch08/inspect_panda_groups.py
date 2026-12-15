"""How Menagerie separates visual and collision geometry: the Franka Panda."""
from pathlib import Path

import mujoco
import numpy as np
from snapshot import snapshot, IMG_DIR

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))

for group in [2, 3]:
    geoms = np.where(model.geom_group == group)[0]
    collides = (model.geom_contype[geoms] | model.geom_conaffinity[geoms]) != 0
    meshes = model.geom_dataid[geoms][model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_MESH]
    print(f"group {group}: {len(geoms):2d} geoms, {collides.sum():2d} can collide, "
          f"{model.mesh_vertnum[meshes].sum():6d} mesh vertices")

data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)
option = mujoco.MjvOption()
for name, groups in [("panda_visual", [0, 1, 2]), ("panda_collision", [0, 1, 3])]:
    option.geomgroup[:] = 0
    option.geomgroup[groups] = 1
    snapshot(model, data, IMG_DIR / "ch08" / f"{name}.png", lookat=[0.25, 0, 0.45], distance=1.6,
             azimuth=140, elevation=-15, width=320, height=400, option=option)
