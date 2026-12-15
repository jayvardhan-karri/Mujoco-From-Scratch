# Render a picture of falling_box.xml without opening a window (the figure in lesson 0.8).
from pathlib import Path

import mujoco
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch00" / "falling_box.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "falling_box.xml"))
data = mujoco.MjData(model)
while data.time < 0.25:              # let things fall a little
    mujoco.mj_step(model, data)

camera = mujoco.MjvCamera()          # a free camera, like the viewer's
camera.lookat[:] = [0.15, 0.05, 0.35]
camera.distance = 2.2
camera.azimuth = 135
camera.elevation = -20

with mujoco.Renderer(model, height=420, width=640) as renderer:   # height comes first!
    renderer.update_scene(data, camera=camera)
    pixels = renderer.render()

OUT.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(pixels).save(OUT)
print("saved", OUT.name, pixels.shape)
