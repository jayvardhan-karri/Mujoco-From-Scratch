"""Render the MJCF generated from the URDF (run urdf_to_mjcf.py first)."""
from pathlib import Path

import mujoco
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "site" / "img" / "ch14" / "urdf_arm.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "simple_arm_generated.xml"))
data = mujoco.MjData(model)
data.ctrl[:] = [0.8, -1.2]
while data.time < 2.0:
    mujoco.mj_step(model, data)

cam = mujoco.MjvCamera()
cam.lookat[:] = [0.2, 0, 0.4]
cam.distance, cam.azimuth, cam.elevation = 1.5, 90, -15  # looking along +y at the x-z plane
opt = mujoco.MjvOption()
opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]   # show collision (group 0) and visual (group 1) geoms
opt.sitegroup[:] = 1

with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=cam, scene_option=opt)
    Image.fromarray(renderer.render()).save(OUT)
print("saved", OUT.name)
