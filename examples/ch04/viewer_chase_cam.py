"""Make the viewer's camera chase the rolling ball."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"
model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("ball").id
        viewer.cam.distance = 2.0      # metres from the ball
        viewer.cam.azimuth = 120       # degrees around the vertical axis
        viewer.cam.elevation = -20     # degrees; negative = looking down

    while viewer.is_running() and data.time < 8.0:
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
