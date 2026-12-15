"""Common mistake: changing qpos and reading site_xpos without recomputing kinematics."""
import mujoco

from panda_utils import load_panda

model, data = load_panda()
print("home       :", data.site("ee").xpos.round(4))

data.qpos[0] = 1.0                              # turn joint1 by 1 rad...
print("stale      :", data.site("ee").xpos.round(4))   # BUG: nothing recomputed yet

mujoco.mj_kinematics(model, data)               # FIX: recompute positions/orientations
print("recomputed :", data.site("ee").xpos.round(4))
