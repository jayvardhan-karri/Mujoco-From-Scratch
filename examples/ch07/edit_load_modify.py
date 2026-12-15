"""Load an XML file into a spec, find elements, change and delete them, recompile."""
from pathlib import Path

import mujoco

spec = mujoco.MjSpec.from_file(str(Path(__file__).parent / "tabletop.xml"))
model = spec.compile()
print("before:", model.nbody, "bodies,", model.ngeom, "geoms,",
      f"block mass = {model.body('block').mass[0]:.3f} kg")
print("bodies in spec:", [body.name for body in spec.bodies])

# Find elements by name ...
block_geom = spec.geom("block_geom")
print("found:", block_geom.name, "in body", block_geom.parent.name, "size", block_geom.size)

# ... and change them
block_geom.size = [0.08, 0.08, 0.04]     # wider, flatter
block_geom.mass = 2.0                    # explicit mass overrides density
block_geom.rgba = [0.1, 0.7, 0.2, 1]     # green
spec.body("block").pos[2] = 0.47         # sit on the table

# Delete a whole body (with its joint and geom) and a single geom
spec.delete(spec.body("ball"))
spec.delete(spec.geom("leg"))
print("spec.body('ball') is now:", spec.body("ball"))

# The old model did not change - it is a separate compiled object
print("old model still has", model.nbody, "bodies")

model = spec.compile()
print("after: ", model.nbody, "bodies,", model.ngeom, "geoms,",
      f"block mass = {model.body('block').mass[0]:.3f} kg")
