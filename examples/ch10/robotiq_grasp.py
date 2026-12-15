"""The Robotiq 2F-85: a linkage gripper. Close it on the box that hangs in its scene."""
from pathlib import Path

import imageio
import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "robotiq_2f85" / "scene.xml"))
data = mujoco.MjData(model)
print("equality constraints:", [mujoco.mjtEq(t).name for t in model.eq_type])
print("cone:", mujoco.mjtCone(model.opt.cone).name, " impratio:", model.opt.impratio)

box = model.geom(model.body("object").geomadr[0]).id
f6 = np.zeros(6)
for ctrl in [0, 255]:                                  # 0 = open, 255 = closed (opposite of Panda!)
    data.ctrl[0] = ctrl
    for _ in range(1500):
        mujoco.mj_step(model, data)
    squeeze = {}
    for i in range(data.ncon):
        c = data.contact[i]
        if box in c.geom:
            other = c.geom[1] if c.geom[0] == box else c.geom[0]
            mujoco.mj_contactForce(model, data, i, f6)
            squeeze[model.geom(other).name] = round(float(f6[0]), 2)
    print(f"ctrl {ctrl:3d}: right_driver {data.joint('right_driver_joint').qpos[0]:.3f} rad, "
          f"left_driver {data.joint('left_driver_joint').qpos[0]:.3f} rad, "
          f"tendon force {data.actuator_force[0]:.2f} N, pad forces {squeeze}")

cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0, 0, 0.12], 0.35, 60, -15
with mujoco.Renderer(model, height=320, width=320) as renderer:
    renderer.update_scene(data, camera=cam)
    imageio.imwrite(Path(__file__).resolve().parents[2] / "site/img/ch10/robotiq_closed.png",
                    renderer.render())
