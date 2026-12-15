"""MuJoCo's built-in pid actuator (added in 3.12) vs the position actuator."""
from pathlib import Path

import mujoco

xml = (Path(__file__).parent / "pendulum.xml").read_text()
MOTOR = '<motor name="torque" joint="hinge" ctrlrange="-15 15"/>'

servos = {
    "position": '<position name="a" joint="hinge" kp="40" kv="6.4"/>',
    "pid (pos)": '<pid name="a" joint="hinge" kp="40" kv="6.4" ki="60" imax="1" input="pos"/>',
    "pid (pos vel)": '<pid name="a" joint="hinge" kp="40" kv="6.4" ki="60" imax="1"/>',
}
for label, line in servos.items():
    model = mujoco.MjModel.from_xml_string(xml.replace(MOTOR, line))
    data = mujoco.MjData(model)
    data.ctrl[0] = 1.0                     # position setpoint is always the first input
    for _ in range(2000):                  # 4 seconds
        mujoco.mj_step(model, data)
    print(f"{label:14s} nu={model.nu} na={model.na}  final angle {data.qpos[0]:.4f} rad")
