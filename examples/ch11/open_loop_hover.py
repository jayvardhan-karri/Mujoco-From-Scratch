"""Open-loop hover: exact hover thrust on every motor, no feedback at all."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "quadrotor.xml"))
data = mujoco.MjData(model)
quad_id = model.body("quad").id
hover = model.body_subtreemass[quad_id] * 9.81 / 4   # N per rotor
steps_per_second = round(1.0 / model.opt.timestep)


def fly(extra_on_motor1, seconds=4):
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    data.ctrl[:] = hover
    data.ctrl[0] *= 1 + extra_on_motor1      # e.g. 0.01 -> motor 1 is 1 % stronger
    for step in range(seconds * steps_per_second):
        mujoco.mj_step(model, data)
        if (step + 1) % steps_per_second == 0:          # once per simulated second
            z_axis = data.xmat[quad_id].reshape(3, 3)[:, 2]  # body z in world frame
            tilt = np.degrees(np.arccos(z_axis[2]))
            print(f"  t={data.time:.0f}s  pos={data.qpos[:3].round(4)}  tilt={tilt:5.1f} deg")


print("perfect motors:")
fly(0.0)
print("motor 1 makes 1 % more thrust:")
fly(0.01)
