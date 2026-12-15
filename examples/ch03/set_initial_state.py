from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)
box = model.body("box").id

# Start pose: 2 m up, tilted 30 degrees about x. Start velocity: thrown sideways and spinning.
angle = np.radians(30)
data.qpos[0:3] = [0.0, 0.0, 2.0]
data.qpos[3:7] = [np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0]
data.qvel[0:3] = [1.5, 0.0, 3.0]           # m/s, world frame
data.qvel[3:6] = [0.0, 0.0, 4.0]           # rad/s, box frame
mujoco.mj_forward(model, data)             # make xpos/xmat match the new qpos

print(f"start:  box at {data.xpos[box].round(3)}, z-axis {data.xmat[box].reshape(3, 3)[:, 2].round(3)}")

while data.time < 0.5:
    mujoco.mj_step(model, data)
mujoco.mj_forward(model, data)             # sync world-frame values with final qpos
print(f"t=0.5s: box at {data.xpos[box].round(3)}, speed up = {data.qvel[2]:.3f} m/s")
