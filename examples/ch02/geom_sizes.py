"""Print how MuJoCo stores the size of each geom in geom_gallery.xml (lesson 2.3)."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "geom_gallery.xml"))

for i in range(model.ngeom):
    name = model.geom(i).name
    kind = mujoco.mjtGeom(model.geom_type[i]).name
    print(f"{name:10s} {kind:16s} size = {model.geom_size[i]}")
