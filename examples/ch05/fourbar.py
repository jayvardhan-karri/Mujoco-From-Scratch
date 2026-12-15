"""A four-bar linkage: a kinematic loop closed with a connect constraint."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "fourbar.xml"))
data = mujoco.MjData(model)
print("nq =", model.nq, " neq =", model.neq, " (3 joints, but only 1 degree of freedom)")

data.ctrl[0] = 2 * np.pi * 0.5                 # crank speed target: half a turn per second
worst_gap, rocker = 0.0, []
while data.time < 4.0:
    mujoco.mj_step(model, data)
    gap = np.linalg.norm(data.site("coupler_end").xpos - data.site("rocker_end").xpos)
    worst_gap = max(worst_gap, gap)
    rocker.append(data.joint("rocker_joint").qpos[0])

print(f"crank turned {np.degrees(data.joint('crank_joint').qpos[0]):.0f} deg")
print(f"rocker swings between {np.degrees(min(rocker)):.1f} and {np.degrees(max(rocker)):.1f} deg")
print(f"largest gap at the closed joint: {worst_gap * 1000:.3f} mm")

data.eq_active[0] = 0                           # switch the constraint OFF at runtime...
for _ in range(500):
    mujoco.mj_step(model, data)
gap = np.linalg.norm(data.site("coupler_end").xpos - data.site("rocker_end").xpos)
print(f"0.5 s after disabling it, the gap is {gap * 1000:.0f} mm")
