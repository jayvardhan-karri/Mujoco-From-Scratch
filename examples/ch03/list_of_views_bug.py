from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
data = mujoco.MjData(model)
data.qpos[0] = 1.0

wrong, right = [], []
for _ in range(3):
    mujoco.mj_step(model, data, 100)
    wrong.append(data.qpos)            # BUG: appends a VIEW of data's memory
    right.append(data.qpos.copy())     # appends a snapshot

print("wrong:", wrong)
print("right:", right)
