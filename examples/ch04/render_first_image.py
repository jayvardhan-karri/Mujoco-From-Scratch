"""Render one image of the demo scene offscreen and save it as a PNG."""
from pathlib import Path

import mujoco
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "first_render.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)     # compute positions, including camera poses

renderer = mujoco.Renderer(model, height=480, width=640)   # height first!
renderer.update_scene(data, camera="overview")
pixels = renderer.render()
renderer.close()

print("type :", type(pixels).__name__)
print("shape:", pixels.shape, " dtype:", pixels.dtype)
print("min/max:", pixels.min(), pixels.max())
print("top-left pixel (sky) RGB:", pixels[0, 0])

Image.fromarray(pixels).save(OUT)
print("saved", OUT.name)
