from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)
box = model.body("box").id

for _ in range(100):                     # 100 steps = 0.2 s of falling
    mujoco.mj_step(model, data)

print(f"after mj_step:    qpos z = {data.qpos[2]:.6f}   xpos z = {data.xpos[box, 2]:.6f}")

mujoco.mj_kinematics(model, data)        # recompute positions from the current qpos
print(f"after kinematics: qpos z = {data.qpos[2]:.6f}   xpos z = {data.xpos[box, 2]:.6f}")
