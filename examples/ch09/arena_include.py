"""Load arena_include.xml, which <include>s the Menagerie panda.xml."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "arena_include.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)   # no prefix this time
for _ in range(500):
    mujoco.mj_step(model, data)
print("actuators:", [model.actuator(i).name for i in range(model.nu)])
print("hand at", data.body("hand").xpos.round(3))
print("cube at", data.body("red_cube").xpos.round(3))
