"""Load the Franka Panda scene, reset to its 'home' keyframe and let it hold the pose."""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
data = mujoco.MjData(model)

key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
mujoco.mj_resetDataKeyframe(model, data, key_id)   # sets qpos AND ctrl from the keyframe
mujoco.mj_forward(model, data)

np.set_printoptions(precision=4, suppress=True)
print("qpos :", data.qpos)
print("ctrl :", data.ctrl)
print("hand at", data.body("hand").xpos)

for _ in range(int(2.0 / model.opt.timestep)):     # simulate 2 seconds
    mujoco.mj_step(model, data)

print(f"after {data.time:.1f} s:")
print("qpos :", data.qpos)
print("hand at", data.body("hand").xpos)
