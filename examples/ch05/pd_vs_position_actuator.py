"""Hand-written PD (motor actuator) vs MuJoCo's built-in position actuator."""
from pathlib import Path

import mujoco
import numpy as np

xml = (Path(__file__).parent / "pendulum.xml").read_text()
KP, KD, TARGET = 40.0, 3.0, 1.0

# Model A: the motor from pendulum.xml, PD computed in Python
model_a = mujoco.MjModel.from_xml_string(xml)
# Model B: swap the motor for a position actuator with the same gains
model_b = mujoco.MjModel.from_xml_string(xml.replace(
    '<motor name="torque" joint="hinge" ctrlrange="-15 15"/>',
    f'<position name="servo" joint="hinge" kp="{KP}" kv="{KD}" forcerange="-15 15"/>'))
data_a, data_b = mujoco.MjData(model_a), mujoco.MjData(model_b)

max_diff = 0.0
for _ in range(1500):                                       # 3 seconds
    data_a.ctrl[0] = KP * (TARGET - data_a.qpos[0]) - KD * data_a.qvel[0]
    data_b.ctrl[0] = TARGET                                 # position actuator: ctrl = target
    mujoco.mj_step(model_a, data_a)
    mujoco.mj_step(model_b, data_b)
    max_diff = max(max_diff, abs(data_a.qpos[0] - data_b.qpos[0]))

print(f"hand PD   : angle {data_a.qpos[0]:.6f} rad")
print(f"position  : angle {data_b.qpos[0]:.6f} rad")
print(f"largest difference over 3 s: {max_diff:.2e} rad")
