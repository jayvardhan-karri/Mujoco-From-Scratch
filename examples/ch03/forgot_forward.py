from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)
tip = model.site("tip").id

mujoco.mj_forward(model, data)
print("hanging, tip at:             ", data.site_xpos[tip])

data.qpos[:] = [np.pi / 2, 0.0]        # swing the arm out horizontally
print("tip right after editing qpos:", data.site_xpos[tip])   # BUG: stale value

mujoco.mj_forward(model, data)         # recompute everything from qpos/qvel
print("tip after mj_forward:        ", data.site_xpos[tip])
print("time is still", data.time)      # mj_forward does not advance time
