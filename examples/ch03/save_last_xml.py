from pathlib import Path

import mujoco

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

model = mujoco.MjModel.from_xml_path(str(HERE / "double_pendulum.xml"))
model.opt.timestep = 0.0005                  # a change made in Python...

# Save the most recently loaded XML, updated with the model's current values
mujoco.mj_saveLastXML(str(OUT / "double_pendulum_saved.xml"), model)

text = (OUT / "double_pendulum_saved.xml").read_text()
print(text[:text.index("<worldbody>")])       # just the top part
