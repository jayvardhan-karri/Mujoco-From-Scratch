"""Perspective vs orthographic projection of the same row of cubes."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch04" / "camera_projection.png"

cubes = "\n".join(
    f'<geom type="box" size=".2 .2 .2" pos="{0.6 * (i % 2) - 0.3} {1.2 * i} .2" rgba="{0.2 + 0.15 * i} .4 .8 1"/>'
    for i in range(5))
XML = f"""
<mujoco>
  <worldbody>
    <light pos="0 -2 4" dir="0 .4 -1"/>
    <geom type="plane" size="6 8 .1" rgba=".85 .85 .85 1"/>
    {cubes}
    <camera name="perspective" pos="0 -4 3" xyaxes="1 0 0 0 .423 .906" fovy="45"/>
    <camera name="orthographic" pos="0 -4 3" xyaxes="1 0 0 0 .423 .906"
            projection="orthographic" fovy="3.5"/>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

tiles = []
with mujoco.Renderer(model, 240, 320) as renderer:
    for cam in ["perspective", "orthographic"]:
        renderer.update_scene(data, camera=cam)
        tile = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, 90, 15), fill=(0, 0, 0))
        draw.text((4, 2), cam, fill=(255, 255, 255))
        tiles.append(np.asarray(tile))
        cam_id = model.camera(cam).id
        proj = mujoco.mjtProjection(model.cam_projection[cam_id]).name
        print(f"{cam:<12} cam_projection = {proj}, fovy = {model.cam_fovy[cam_id]}")
Image.fromarray(np.hstack(tiles)).save(OUT)
