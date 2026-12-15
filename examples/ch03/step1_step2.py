from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
a = mujoco.MjData(model)
b = mujoco.MjData(model)
key = model.key("horizontal").id
mujoco.mj_resetDataKeyframe(model, a, key)
mujoco.mj_resetDataKeyframe(model, b, key)

for _ in range(1000):
    # One-call version: set the control from the CURRENT state, then step
    a.ctrl[0] = -2.0 * a.qvel[0]
    mujoco.mj_step(model, a)

    # Two-call version: positions/velocities first, then decide, then finish the step
    mujoco.mj_step1(model, b)               # kinematics, velocities, ... (no control yet)
    b.ctrl[0] = -2.0 * b.qvel[0]            # here you could also read b.xpos, sensors, ...
    mujoco.mj_step2(model, b)               # forces -> acceleration -> integrate

print("mj_step       :", a.qpos.round(6))
print("mj_step1 + 2  :", b.qpos.round(6))
