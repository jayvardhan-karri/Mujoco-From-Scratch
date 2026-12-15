"""Two classic <size> and <visual> problems, and their messages (lesson 2.10)."""
import mujoco

# 1. Too little memory: the simulation warns as soon as it needs more.
XML = """
<mujoco>
  <size memory="2K"/>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.05"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_step(model, data)

# 2. An offscreen image bigger than <visual><global offwidth/offheight>.
model = mujoco.MjModel.from_xml_string("<mujoco/>")
try:
    renderer = mujoco.Renderer(model, height=720, width=1280)
except ValueError as err:
    print("ValueError:", err)
