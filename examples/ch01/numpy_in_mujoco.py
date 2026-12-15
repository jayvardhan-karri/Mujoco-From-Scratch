# MuJoCo's state and model are full of NumPy arrays. Let's look at a few.
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
    <body name="box" pos="1 0 0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.2 0.3" mass="2"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)           # compute positions etc. from qpos (lesson 3.6)

print(type(data.qpos), data.qpos.shape, data.qpos.dtype)
print("qpos =", data.qpos)
print("ball position   :", data.qpos[0:3])
print("ball quaternion :", data.qpos[3:7])
print("box position    :", data.qpos[7:10])

print("xpos shape:", data.xpos.shape)    # one row (x, y, z) per body, row 0 = world
print(data.xpos)
print("box row   :", data.xpos[2], " all heights:", data.xpos[:, 2])

print("body masses:", model.body_mass)
print("geom sizes :\n", model.geom_size)
print("total mass :", np.sum(model.body_mass))
