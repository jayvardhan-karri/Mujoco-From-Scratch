"""Run our own simulation loop and watch it live in a passive viewer."""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # The window stays open until the user closes it (or 10 s of sim time pass).
    while viewer.is_running() and data.time < 10.0:
        mujoco.mj_step(model, data)   # we advance the physics ourselves...
        viewer.sync()                 # ...and tell the viewer to redraw
        time.sleep(model.opt.timestep)  # crude pacing, improved in lesson 4.3

print(f"Loop ended at t = {data.time:.2f} s")
print("Ball position:", data.body("ball").xpos.round(3))
