"""Side-by-side pictures of the Skydio X2 and the Crazyflie 2 at their hover keyframes."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
IMG = Path(__file__).resolve().parents[2] / "site" / "img" / "ch11"

images = []
for folder, distance in [("skydio_x2", 1.1), ("bitcraze_crazyflie_2", 0.22)]:
    model = mujoco.MjModel.from_xml_path(str(MENAGERIE / folder / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = data.xipos[1]    # centre of mass of the drone body
    cam.distance, cam.azimuth, cam.elevation = distance, -140, -25
    with mujoco.Renderer(model, height=360, width=420) as renderer:
        renderer.update_scene(data, camera=cam)
        images.append(renderer.render())
Image.fromarray(np.hstack(images)).save(IMG / "menagerie_drones.png")
print("saved menagerie_drones.png")
