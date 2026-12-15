"""Lesson 12.2: how stiff must the PD controller be? Hold 'home' for 3 s with different gains."""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)
q_target = model.key("home").qpos[7:].copy()

print(" kp    kd   base z [m]   worst joint error [rad]")
for kp, kd in [(10, 1), (20, 1), (40, 2), (80, 4), (300, 5), (1000, 10), (80, -4)]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    while data.time < 3.0:
        data.ctrl[:] = kp * (q_target - data.qpos[7:]) - kd * data.qvel[6:]
        mujoco.mj_step(model, data)
    err = np.abs(q_target - data.qpos[7:]).max()
    print(f"{kp:4d}  {kd:4d}     {data.qpos[2]:.3f}        {err:.3f}")
