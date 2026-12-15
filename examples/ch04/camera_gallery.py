"""Render the demo scene from every camera defined in the XML."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "camera_gallery.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
while data.time < 1.0:              # let the ball roll part-way down the ramp
    mujoco.mj_step(model, data)

tiles = []
with mujoco.Renderer(model, height=240, width=320) as renderer:
    for cam_id in range(model.ncam):
        cam = model.camera(cam_id)
        mode = mujoco.mjtCamLight(cam.mode[0]).name.removeprefix("mjCAMLIGHT_").lower()
        print(f"camera {cam_id}: {cam.name:<11} mode={mode:<10} body={model.body(cam.bodyid[0]).name}")
        renderer.update_scene(data, camera=cam.name)
        tile = Image.fromarray(renderer.render())
        ImageDraw.Draw(tile).text((6, 4), f"{cam.name} ({mode})", fill=(255, 255, 255))
        tiles.append(np.asarray(tile))

sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
Image.fromarray(sheet).save(OUT)
print("saved", OUT.name, sheet.shape)
