"""Turn on MuJoCo's built-in visualizations with an MjvOption (scene_option)."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "vis_options.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
while data.time < 1.52:            # the moment the ball hits the red box
    mujoco.mj_step(model, data)
print(f"t = {data.time:.2f} s, {data.ncon} active contacts")

model.vis.map.force = 0.02         # longer force arrows (default 0.005)
model.vis.scale.contactwidth = 0.2   # contact discs: radius, relative to mean body size
model.vis.scale.contactheight = 0.05 # ... and thickness

cam = mujoco.MjvCamera()
cam.lookat[:] = [1.0, 0.0, 0.15]
cam.distance, cam.azimuth, cam.elevation = 1.6, 55, -20

panels = {}
opt = mujoco.MjvOption()                                   # 1) defaults
panels["default"] = mujoco.MjvOption()

opt = mujoco.MjvOption()                                   # 2) contacts (see-through)
opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
panels["contacts + forces (transparent)"] = opt

opt = mujoco.MjvOption()                                   # 3) frames and labels
opt.frame = mujoco.mjtFrame.mjFRAME_BODY
opt.label = mujoco.mjtLabel.mjLABEL_BODY
panels["body frames + body labels"] = opt

opt = mujoco.MjvOption()                                   # 4) hide geom group 0, show COM
opt.geomgroup[0] = False          # every geom in this scene is in group 0 ...
opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
panels["geom group 0 hidden + COM"] = opt

tiles = []
with mujoco.Renderer(model, 240, 320) as renderer:
    for title, option in panels.items():
        renderer.update_scene(data, camera=cam, scene_option=option)
        tile = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, 7 * len(title) + 8, 15), fill=(0, 0, 0))
        draw.text((4, 2), title, fill=(255, 255, 255))
        tiles.append(np.asarray(tile))
Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(OUT)
