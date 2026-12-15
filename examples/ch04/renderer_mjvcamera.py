"""Use an MjvCamera with the offscreen Renderer: an orbit and a chase camera."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
IMG_DIR = HERE.parents[1] / "site" / "img" / "ch04"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

cam = mujoco.MjvCamera()                 # starts as a free camera
mujoco.mjv_defaultFreeCamera(model, cam)
print(f"default free camera: lookat={cam.lookat.round(2)}, distance={cam.distance:.2f}, "
      f"azimuth={cam.azimuth}, elevation={cam.elevation}")

with mujoco.Renderer(model, 180, 240) as renderer:
    # 1) Orbit: same lookat and distance, four different azimuths.
    cam.lookat[:] = [0.0, 0.0, 0.3]
    cam.distance, cam.elevation = 4.0, -25
    orbit = []
    for azimuth in [0, 90, 180, 270]:
        cam.azimuth = azimuth
        renderer.update_scene(data, camera=cam)
        orbit.append(renderer.render())
    Image.fromarray(np.hstack(orbit)).save(IMG_DIR / "orbit_frames.png")

    # 2) Chase: a tracking camera keeps the ball centred while it rolls.
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = model.body("ball").id
    cam.distance, cam.azimuth, cam.elevation = 1.5, 60, -20
    chase = []
    for t in [0.5, 1.0, 1.5, 2.0]:
        while data.time < t:
            mujoco.mj_step(model, data)
        renderer.update_scene(data, camera=cam)
        chase.append(renderer.render())
        print(f"t={data.time:.1f} s  ball at {data.body('ball').xpos.round(2)}  "
              f"camera lookat {cam.lookat.round(2)}")
    Image.fromarray(np.hstack(chase)).save(IMG_DIR / "chase_frames.png")
