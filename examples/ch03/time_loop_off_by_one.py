from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

T = 3.0                       # we want 3 s = 1500 steps of 0.002 s
steps = 0
while data.time < T:          # looks right...
    mujoco.mj_step(model, data)
    steps += 1

print("steps taken:", steps)
print("data.time:  ", repr(data.time))
