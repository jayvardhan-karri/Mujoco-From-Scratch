"""Render the landing-gear drone used in lesson 6.5 (resting on the floor)."""
from pathlib import Path

import mujoco
from PIL import Image

HERE = Path(__file__).parent
xml = (HERE / "landing_drone.xml").read_text().replace("{foot_solref}", "0.02 1")
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
while data.time < 1.0:
    mujoco.mj_step(model, data)

cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.08]
cam.distance, cam.azimuth, cam.elevation = 0.7, 120, -20
with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=cam)
    Image.fromarray(renderer.render()).save(HERE.parents[1] / "site" / "img" / "ch06" / "landing_drone.png")
print("saved landing_drone.png")
