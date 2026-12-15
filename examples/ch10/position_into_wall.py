"""For comparison: the stiff position servos, commanded (via IK) to the same point behind the wall."""
import mujoco
import numpy as np

from ik import solve_ik
from panda_utils import panda_spec

spec = panda_spec()                                   # Menagerie's position actuators
spec.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.75, 0, 0.4],
                        size=[0.05, 0.4, 0.4], rgba=[0.6, 0.6, 0.7, 1])
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
wall = model.geom("wall").id
FORWARD = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
q_goal, _ = solve_ik(model, data, "ee", np.array([0.75, 0, 0.45]), FORWARD,
                     q_posture=model.key("home").qpos[:7])      # IK knows nothing about the wall
q_start = data.qpos[:7].copy()
f6 = np.zeros(6)
while data.time < 4.0:
    s = np.clip((data.time - 0.5) / 2.0, 0, 1)
    data.ctrl[:7] = q_start + (q_goal - q_start) * (10 * s**3 - 15 * s**4 + 6 * s**5)
    mujoco.mj_step(model, data)
force = 0.0
for i in range(data.ncon):
    if wall in data.contact[i].geom:
        mujoco.mj_contactForce(model, data, i, f6)
        force += f6[0]
print(f"gripper x = {data.site('ee').xpos[0]:.3f} m, wall force = {force:.1f} N")
print("actuator forces (N m):", data.actuator_force[:7].round(1))
