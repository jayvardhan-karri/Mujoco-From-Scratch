from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
data = mujoco.MjData(model)
data.qpos[0] = 0.5

a = data.qpos           # 1
b = data.qpos.copy()    # 2
c = data.qpos[0]        # 3
mujoco.mj_step(model, data, 250)

print(a[0], b[0], c)
