"""Common mistake: set the joint angles but forget that ctrl is a *target position*."""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
data = mujoco.MjData(model)

home = model.key("home").qpos           # the keyframe's joint angles
data.qpos[:] = home                     # BUG: ctrl is still all zeros
mujoco.mj_forward(model, data)
print("start  hand z = %.3f  fingers = %.3f" % (data.body("hand").xpos[2], data.qpos[7]))

for _ in range(1000):                   # 2 seconds
    mujoco.mj_step(model, data)
np.set_printoptions(precision=3, suppress=True)
print("after 2 s qpos =", data.qpos)
print("        hand z = %.3f  fingers = %.3f" % (data.body("hand").xpos[2], data.qpos[7]))
