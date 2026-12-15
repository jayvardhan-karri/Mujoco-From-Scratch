"""Check the table exercise: sizes, masses, and where the ball ends up (chapter 2 quiz)."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "table.xml"))
data = mujoco.MjData(model)

print(f"bodies: {model.nbody}  geoms: {model.ngeom}  nq: {model.nq}  nv: {model.nv}")
print(f"table mass: {model.body('table').mass[0]:.2f} kg   ball mass: {model.body('ball').mass[0]:.2f} kg")

while data.time < 2.0:
    mujoco.mj_step(model, data)

print(f"after {data.time:.1f} s: ball centre at z = {data.body('ball').xpos[2]:.3f} m, "
      f"table top surface at z = {data.body('table').xpos[2] + 0.74:.3f} m")
