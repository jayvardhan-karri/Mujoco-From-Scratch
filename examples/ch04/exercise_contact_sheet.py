"""Chapter 4 quiz solution: a labelled 3-camera contact sheet of the demo scene."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "exercise_contact_sheet.png"
CAMERAS = ["overview", "side", "ball_chase"]
H, W = 240, 320

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
while data.time < 1.2:
    mujoco.mj_step(model, data)

tiles = []
with mujoco.Renderer(model, height=H, width=W) as renderer:
    for name in CAMERAS:
        renderer.update_scene(data, camera=name)
        tile = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, H - 18, W, H), fill=(0, 0, 0))
        draw.text((6, H - 15), f"{name}   t = {data.time:.2f} s", fill=(255, 255, 255))
        tiles.append(np.asarray(tile))

gap = np.full((H, 4, 3), 255, dtype=np.uint8)            # white separator
sheet = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])
Image.fromarray(sheet).save(OUT)
print("contact sheet:", sheet.shape, "->", OUT.name)
