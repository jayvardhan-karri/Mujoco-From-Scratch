"""Compare camera modes on a rolling ball: fixed-in-body, track and targetbody."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch04" / "camera_modes.png"

XML = """
<mujoco>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".8 .8 .8" rgb2=".5 .5 .55" width="64" height="64"/>
    <material name="grid" texture="grid" texrepeat="10 10"/>
    <texture type="skybox" builtin="gradient" rgb1=".6 .8 1" rgb2=".2 .3 .5" width="64" height="64"/>
  </asset>
  <worldbody>
    <light pos="0 0 4"/>
    <geom type="plane" size="5 5 .1" material="grid"/>
    <geom type="box" size=".1 .1 .3" pos="2 .6 .3" rgba=".2 .4 .9 1"/>
    <camera name="watcher" pos="1 -3 1.5" mode="targetbody" target="ball"/>
    <body name="ball" pos="0 0 .2">
      <freejoint/>
      <geom type="sphere" size=".2" rgba="1 .5 0 1"/>
      <geom type="box" size=".05 .05 .05" pos="0 0 .2" rgba="0 0 0 1"/>  <!-- a marker -->
      <camera name="glued" mode="fixed" pos="-1.5 0 .5" xyaxes="0 -1 0 .3 0 1"/>
      <camera name="tracker" mode="track" pos="-1.5 0 .5" xyaxes="0 -1 0 .3 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
data.qvel[0] = 2.0            # roll along +x at 2 m/s ...
data.qvel[4] = 2.0 / 0.2      # ... spinning about y at v / r, so it rolls without slipping

rows = []
with mujoco.Renderer(model, 180, 240) as renderer:
    for t in [0.0, 0.25, 0.5]:
        while data.time < t:
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)   # make sure poses match the state at t = 0
        tiles = []
        for cam in ["glued", "tracker", "watcher"]:
            renderer.update_scene(data, camera=cam)
            tile = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(tile)
            draw.rectangle((0, 0, 130, 15), fill=(0, 0, 0))
            draw.text((4, 2), f"{cam}  t={data.time:.2f} s", fill=(255, 255, 255))
            tiles.append(np.asarray(tile))
        rows.append(np.hstack(tiles))
        print(f"t={data.time:.2f}  ball x={data.body('ball').xpos[0]:.2f}  "
              f"glued cam z-axis={data.cam('glued').xmat.reshape(3, 3)[:, 2].round(2)}")

Image.fromarray(np.vstack(rows)).save(OUT)
print("saved", OUT.name)
