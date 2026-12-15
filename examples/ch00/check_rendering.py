# Check that off-screen rendering works (useful on Ubuntu, WSL2 and headless servers).
import os

import mujoco

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL", "(not set: platform default)"))

model = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom type="sphere" pos="0 0 0.2" size="0.2" rgba="0.9 0.2 0.2 1"/>
  </worldbody>
</mujoco>""")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

with mujoco.Renderer(model, height=120, width=160) as renderer:
    renderer.update_scene(data)
    image = renderer.render()

print("image shape:", image.shape, "dtype:", image.dtype)
print("mean brightness:", round(float(image.mean()), 1), "(0 would mean a black image: something is wrong)")
