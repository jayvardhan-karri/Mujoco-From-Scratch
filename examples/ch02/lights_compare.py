"""Render the four lighting variants side by side into one image (lesson 2.9).

Usage: .venv\\Scripts\\python.exe examples\\ch02\\lights_compare.py
"""
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch02" / "lights_compare.png"
VARIANTS = ["headlight", "directional", "spot", "colored"]
W, H = 320, 240

sheet = Image.new("RGB", (2 * W, 2 * H))
for k, name in enumerate(VARIANTS):
    model = mujoco.MjModel.from_xml_path(str(HERE / f"lights_{name}.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 110, -25, 3.0
    camera.lookat[:] = [0, 0, 0.3]
    with mujoco.Renderer(model, height=H, width=W) as renderer:
        renderer.update_scene(data, camera=camera)
        tile = Image.fromarray(renderer.render())
    ImageDraw.Draw(tile).text((8, 6), f"lights_{name}.xml", fill=(255, 255, 255))
    sheet.paste(tile, ((k % 2) * W, (k // 2) * H))

sheet.save(OUT, optimize=True)
print("saved", OUT.name)
