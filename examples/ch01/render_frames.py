# Figure for lesson 1.5: the world frame and a rotated body frame, drawn by MuJoCo.
from pathlib import Path

import mujoco
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch01" / "frames.png"

XML = """
<mujoco>
  <visual>
    <scale framelength="3.5" framewidth="0.12"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.7 0.8" rgb2="0.2 0.25 0.3" width="128" height="128"/>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.85 0.85 0.85" rgb2="0.75 0.75 0.75"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <site name="world_origin" pos="0 0 0" size="0.04"/>
    <geom type="plane" size="3 3 0.1" material="grid"/>
    <body name="base" pos="2 1 0.5" euler="0 0 90">
      <geom type="box" size="0.3 0.15 0.1" rgba="0.3 0.5 0.9 0.5"/>
      <site name="base_origin" pos="0 0 0" size="0.04"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

option = mujoco.MjvOption()
option.frame = mujoco.mjtFrame.mjFRAME_SITE       # draw a frame at every site

camera = mujoco.MjvCamera()
camera.lookat[:] = [1.1, 0.6, 0.4]
camera.distance = 4.6
camera.azimuth = 35
camera.elevation = -25

with mujoco.Renderer(model, height=400, width=600) as renderer:
    renderer.update_scene(data, camera=camera, scene_option=option)
    Image.fromarray(renderer.render()).save(OUT.parent.mkdir(parents=True, exist_ok=True) or OUT)
print("saved", OUT.name)
