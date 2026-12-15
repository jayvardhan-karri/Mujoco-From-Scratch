from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

# Turn the box 90 degrees about z (quaternion [w x y z])
data.qpos[3:7] = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]

# Free joint velocity: [vx vy vz] in the world frame, then [wx wy wz] in the BODY frame
data.qvel[:] = [1.0, 0.0, 2.0, 0.0, 0.0, 3.0]   # moving +x and up, spinning about z
mujoco.mj_forward(model, data)

box = model.body("box").id
corner = model.site("corner").id
vel = np.zeros(6)                                # output buffer: [wx wy wz vx vy vz]

mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, box, vel, 0)
print("box,    world frame: rot", vel[:3], " lin", vel[3:])

mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, corner, vel, 0)
print("corner, world frame: rot", vel[:3], " lin", vel[3:])

mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, corner, vel, 1)
print("corner, local frame: rot", vel[:3], " lin", vel[3:])

