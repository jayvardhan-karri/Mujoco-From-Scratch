"""Three Renderer mistakes and the errors they produce."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <camera name="front" pos="0 -2 1" xyaxes="1 0 0 0 .5 1"/>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)   # no <visual><global ...>: 640 x 480 limit
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("offscreen buffer:", model.vis.global_.offwidth, "x", model.vis.global_.offheight)

# Mistake 1: a full-HD image without enlarging the offscreen buffer.
try:
    mujoco.Renderer(model, height=1080, width=1920)
except ValueError as err:
    print("\n1)", err)

# Mistake 2: (width, height) order - 640 is taken as the height.
try:
    mujoco.Renderer(model, 640, 480)
except ValueError as err:
    print("\n2)", err)

# Mistake 3: a typo in the camera name.
with mujoco.Renderer(model, 240, 320) as renderer:
    try:
        renderer.update_scene(data, camera="frnot")
    except ValueError as err:
        print("\n3)", err)
