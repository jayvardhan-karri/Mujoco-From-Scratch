"""The same PD controller installed as a MuJoCo control callback."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
data = mujoco.MjData(model)
calls = 0


def pd_callback(m, d):
    """MuJoCo calls this inside every mj_step (and mj_forward), right before
    it computes actuator forces."""
    global calls
    calls += 1
    d.ctrl[0] = 40.0 * (1.0 - d.qpos[0]) - 3.0 * d.qvel[0]


mujoco.set_mjcb_control(pd_callback)      # install: affects EVERY model and data!
try:
    for _ in range(1000):
        mujoco.mj_step(model, data)        # no control code in our loop any more
finally:
    mujoco.set_mjcb_control(None)          # always uninstall when done

print(f"t = {data.time:.2f} s, angle = {data.qpos[0]:.3f} rad, callback ran {calls} times")
