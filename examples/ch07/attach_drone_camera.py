"""Drone corner: attach a home-made camera gimbal under the Skydio X2 from Menagerie."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from snapshot import IMG_DIR

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"


def make_gimbal():
    spec = mujoco.MjSpec()
    gimbal = spec.worldbody.add_body(name="gimbal")
    gimbal.add_joint(name="tilt", axis=[0, 1, 0], range=[-10, 80], damping=0.01)
    gimbal.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.025, 0.015], mass=0.05,
                    rgba=[0.1, 0.1, 0.1, 1])
    gimbal.add_camera(name="fpv", pos=[0.025, 0, 0], xyaxes=[0, -1, 0, 0, 0, 1], fovy=80)
    act = spec.add_actuator(name="tilt", target="tilt", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=0.5, dampratio=1)
    return spec


drone = mujoco.MjSpec.from_file(str(MENAGERIE / "skydio_x2" / "scene.xml"))
mass_before = drone.compile().body("x2").subtreemass[0]
mount = drone.body("x2").add_frame(pos=[0.12, 0, -0.03])      # under the nose
drone.attach(make_gimbal(), prefix="cam/", frame=mount)
drone.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[2, 0, 0.5], size=[0.3, 0.3, 0.5],
                         rgba=[0.8, 0.3, 0.2, 1])            # something to look at

model = drone.compile()
print(f"drone mass: {mass_before:.3f} -> {model.body('x2').subtreemass[0]:.3f} kg")
print("cameras:", [model.camera(i).name for i in range(model.ncam)])

data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
data.joint("cam/tilt").qpos = np.radians(15)                  # look slightly down
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=240, width=320) as renderer:
    renderer.update_scene(data, camera="cam/fpv")
    Image.fromarray(renderer.render()).save(IMG_DIR / "ch07" / "drone_fpv.png")
