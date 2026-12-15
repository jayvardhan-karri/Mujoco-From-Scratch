"""Create the mesh files used in chapter 8 (no downloads needed).

wedge.obj     - written by hand as text (a ramp: 8 numbers per line is all an OBJ needs)
propeller.stl - a hub and two pitched blades, built with trimesh
cup.stl       - an open cup (a concave shape), built with trimesh
"""
from pathlib import Path

import numpy as np
import trimesh

ASSETS = Path(__file__).parent / "assets"
ASSETS.mkdir(exist_ok=True)

# 1. A wedge (ramp) 0.4 m long, 0.3 m wide, 0.15 m high, written as OBJ text
wedge = """# wedge: v = vertex (x y z), f = face (1-based vertex indices, counter-clockwise from outside)
v 0.0 -0.15 0.0
v 0.4 -0.15 0.0
v 0.4 -0.15 0.15
v 0.0  0.15 0.0
v 0.4  0.15 0.0
v 0.4  0.15 0.15
f 1 2 3
f 4 6 5
f 1 4 5 2
f 2 5 6 3
f 1 3 6 4
"""
(ASSETS / "wedge.obj").write_text(wedge)

# 2. A propeller: a hub cylinder plus two thin blades twisted by +-15 degrees
hub = trimesh.creation.cylinder(radius=0.012, height=0.012)
blades = []
for side in [+1, -1]:
    blade = trimesh.creation.box(extents=[0.11, 0.022, 0.002])
    blade.apply_transform(trimesh.transformations.rotation_matrix(np.radians(15 * side), [1, 0, 0]))
    blade.apply_translation([side * 0.06, 0, 0])
    blades.append(blade)
propeller = trimesh.util.concatenate([hub] + blades)
propeller.export(ASSETS / "propeller.stl")

# 3. A cup: concave on purpose. We spin a 2-D profile (radius, height) around the z-axis.
profile = [[0, 0], [0.08, 0], [0.08, 0.12], [0.07, 0.12], [0.07, 0.01], [0, 0.01]]
cup = trimesh.creation.revolve(np.array(profile), sections=32)
cup.export(ASSETS / "cup.stl")

for name in ["wedge.obj", "propeller.stl", "cup.stl"]:
    mesh = trimesh.load(ASSETS / name)
    print(f"{name:14s} {len(mesh.vertices):4d} vertices {len(mesh.faces):4d} triangles"
          f"  size {np.round(mesh.extents, 3)}  watertight={mesh.is_watertight}")
