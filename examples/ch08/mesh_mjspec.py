"""Meshes with MjSpec: from a file, and from a list of vertices. Assets must be named."""
from pathlib import Path

import mujoco

spec = mujoco.MjSpec()
spec.compiler.meshdir = str(Path(__file__).parent / "assets")

# 1. From a file. The name is NOT taken from the file name in code: you must give one.
spec.add_mesh(name="ramp", file="wedge.obj", scale=[2, 2, 2])

# 2. From raw data: a tetrahedron (4 corners, 4 triangles)
spec.add_mesh(name="tetra",
              uservert=[0, 0, 0,  0.2, 0, 0,  0, 0.2, 0,  0, 0, 0.2],
              userface=[0, 2, 1,  0, 1, 3,  0, 3, 2,  1, 2, 3])

for i, mesh_name in enumerate(["ramp", "tetra"]):
    body = spec.worldbody.add_body(name=f"body_{mesh_name}", pos=[i, 0, 0.5])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name)

model = spec.compile()
for name in ["body_ramp", "body_tetra"]:
    print(f"{name:10s} mass {model.body(name).mass[0]:.3f} kg")

# The 3.16+ rule: an unnamed mesh is a compile error
spec.add_mesh(file="wedge.obj")
try:
    spec.compile()
except ValueError as err:
    print("unnamed mesh ->", str(err).splitlines()[0])
