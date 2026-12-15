"""Orbit the free camera around the scene, then switch to a camera from the XML."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"
model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

ORBIT_SPEED = 30.0   # degrees of azimuth per second of sim time

with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.3]   # point the camera orbits around
        viewer.cam.distance = 4.0
        viewer.cam.elevation = -25

    while viewer.is_running() and data.time < 12.0:
        mujoco.mj_step(model, data)
        with viewer.lock():
            if data.time < 6.0:
                viewer.cam.azimuth = (90 + ORBIT_SPEED * data.time) % 360
            elif viewer.cam.type != mujoco.mjtCamera.mjCAMERA_FIXED:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = model.camera("ball_watch").id
                print(f"t = {data.time:.2f} s: switched to camera 'ball_watch'")
        viewer.sync()
        time.sleep(model.opt.timestep)
