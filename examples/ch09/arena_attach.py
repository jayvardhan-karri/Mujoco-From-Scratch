"""Load arena_attach.xml, which uses <model> + <attach> to place a prefixed Panda on a table."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "arena_attach.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("panda/home").id)
mujoco.mj_forward(model, data)
print("keyframes:", [model.key(i).name for i in range(model.nkey)])
print("first actuator:", model.actuator(0).name)
print("hand at", data.body("panda/hand").xpos.round(3))
