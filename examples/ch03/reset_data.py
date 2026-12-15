from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

print("model.qpos0 (default pose):", model.qpos0)

data.qvel[0] = 2.0                         # give it a push along x
mujoco.mj_step(model, data, 250)           # 250 steps in one call (0.5 s)
print(f"after 0.5 s: time={data.time:.2f} qpos[:3]={data.qpos[:3].round(3)}")

mujoco.mj_resetData(model, data)           # back to the start
print(f"after reset: time={data.time:.2f} qpos[:3]={data.qpos[:3]} qvel={data.qvel}")
