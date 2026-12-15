"""A fixed tendon: one actuator curls three finger joints."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "finger.xml"))
data = mujoco.MjData(model)

for torque in [0.0, 0.1, 0.2, 0.3, 1.0]:
    data.ctrl[0] = torque
    for _ in range(2000):                          # 4 s: plenty of time to settle
        mujoco.mj_step(model, data)
    angles = np.degrees(data.qpos)
    print(f"ctrl {torque:3.1f} -> joints {np.round(angles, 1)} deg,"
          f" tendon length {data.ten_length[0]:.3f}")
