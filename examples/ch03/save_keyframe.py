from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
XML_PATH = HERE / "double_pendulum.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

# Get into an interesting state: start bent, let it swing for 0.7 s
mujoco.mj_resetDataKeyframe(model, data, model.key("bent").id)
mujoco.mj_step(model, data, 700)
print("state to save: time", round(data.time, 3), "qpos", data.qpos.round(4), "qvel", data.qvel.round(4))

# Option 1: overwrite an existing keyframe slot in the in-memory model (the file is untouched)
slot = model.key("hanging").id
mujoco.mj_setKeyframe(model, data, slot)
print("model.key('hanging').qpos is now", model.key("hanging").qpos.round(4))

# Option 2: print a <key> line to paste into the XML yourself
def fmt(values):
    return " ".join(f"{x:.6g}" for x in values)


print(f'<key name="snapshot" time="{data.time:.6g}" qpos="{fmt(data.qpos)}" qvel="{fmt(data.qvel)}"/>')

# Option 3: add a keyframe with MjSpec (chapter 7) and write a new XML file
spec = mujoco.MjSpec.from_file(str(XML_PATH))
spec.add_key(name="snapshot", time=data.time, qpos=data.qpos.tolist(), qvel=data.qvel.tolist())
new_model = spec.compile()
out = HERE / "double_pendulum_snapshot.xml"
out.write_text(spec.to_xml())
print("saved", out.name, "with keys:", [new_model.key(k).name for k in range(new_model.nkey)])

# Check: resetting to the saved key reproduces the state
check = mujoco.MjData(new_model)
mujoco.mj_resetDataKeyframe(new_model, check, new_model.key("snapshot").id)
print("restored qpos equal:", np.allclose(check.qpos, data.qpos), " time:", round(check.time, 3))
