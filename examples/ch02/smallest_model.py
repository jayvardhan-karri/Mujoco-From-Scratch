"""The smallest possible model, and what MuJoCo fills in for you (lesson 2.2)."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_string("<mujoco/>")

print("bodies:", model.nbody, "  geoms:", model.ngeom, "  joints:", model.njnt)
print("nq:", model.nq, "  nv:", model.nv)
print("timestep:", model.opt.timestep)
print("gravity:", model.opt.gravity)
print("integrator:", mujoco.mjtIntegrator(model.opt.integrator).name)

# Ask MuJoCo to write the model it just compiled back out as XML.
saved_path = Path(__file__).parent / "empty_saved.xml"
mujoco.mj_saveLastXML(str(saved_path), model)
print(saved_path.read_text())
