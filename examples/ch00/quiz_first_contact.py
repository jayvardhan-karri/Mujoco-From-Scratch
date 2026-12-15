# Chapter 0 quiz: find the moment the falling ball first touches the floor.
import math

import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

while data.ncon == 0:                 # step until MuJoCo reports a contact
    mujoco.mj_step(model, data)

predicted = math.sqrt(2 * 0.9 / 9.81)     # the centre falls 0.9 m before the sphere touches
print(f"first contact at t = {data.time:.3f} s, z = {data.qpos[2]:.4f} m")
print(f"free-fall formula predicts t = {predicted:.3f} s")
