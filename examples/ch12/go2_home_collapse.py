"""Lesson 12.2: the 'home' keyframe alone does NOT make the Go2 stand.

The Go2 actuators are torque motors, so the keyframe's ctrl values
(0, 0.9, -1.8, ...) are applied as torques in N*m, not as joint angles.
"""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)

# Attempt 1: load the keyframe and just step.
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
while data.time < 2.0:
    mujoco.mj_step(model, data)
print(f"keyframe only : base height after 2 s = {data.qpos[2]:.3f} m")

# Attempt 2: load the keyframe and hold it with a PD controller on every joint.
KP, KD = 60.0, 5.0
q_target = model.key("home").qpos[7:].copy()
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
while data.time < 2.0:
    q, qd = data.qpos[7:], data.qvel[6:]
    data.ctrl[:] = KP * (q_target - q) - KD * qd   # torques, clipped to ctrlrange
    mujoco.mj_step(model, data)
print(f"keyframe + PD : base height after 2 s = {data.qpos[2]:.3f} m")
print("max joint error: %.3f rad" % np.abs(q_target - data.qpos[7:]).max())
