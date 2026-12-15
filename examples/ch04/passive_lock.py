"""Change the model and data safely while the viewer may be reading them."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)
ball_geom = model.geom("ball")
steps_between_kicks = round(2.0 / model.opt.timestep)   # every 2 s of sim time

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running() and data.time < 7.0:
        mujoco.mj_step(model, data)
        step += 1

        if step % steps_between_kicks == 0:
            with viewer.lock():   # the viewer must not read while we write
                is_orange = ball_geom.rgba[2] < 0.5
                ball_geom.rgba = [0.2, 0.2, 1, 1] if is_orange else [1, 0.5, 0, 1]
                data.joint("ball_free").qvel[:3] = [-2.0, 0.0, 1.0]  # vx, vy, vz
            print(f"t = {data.time:.3f} s: kicked the ball, rgba = {ball_geom.rgba}")

        viewer.sync()
        time.sleep(model.opt.timestep)
