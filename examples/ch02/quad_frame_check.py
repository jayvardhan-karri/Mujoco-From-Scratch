"""Inspect the finished drone frame: bodies, geoms, sites and where the rotors are (lesson 2.12)."""
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "quad_frame.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print(f"bodies: {model.nbody}  geoms: {model.ngeom}  sites: {model.nsite}  cameras: {model.ncam}")
print(f"mass of the quad body: {model.body('quad').mass[0]:.3f} kg")
for i in range(model.nsite):
    site = model.site(i)
    print(f"site {site.name:9s} in body frame {site.pos}   in world {data.site_xpos[i]}")
