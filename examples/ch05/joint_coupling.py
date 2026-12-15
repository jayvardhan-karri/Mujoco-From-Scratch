"""A joint equality as a gear pair: small = -2 * big."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="big_gear" pos="0 0 0">
      <joint name="big" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size="0.10 0.01" mass="1"/>
    </body>
    <body name="small_gear" pos="0.15 0 0">
      <joint name="small" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size="0.05 0.01" mass="0.25"/>
    </body>
  </worldbody>
  <equality>
    <!-- joint1 = polynomial(joint2):  small - small0 = 0 + (-2) * (big - big0) -->
    <joint joint1="small" joint2="big" polycoef="0 -2 0 0 0"/>
  </equality>
  <actuator>
    <motor name="drive" joint="big"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

data.ctrl[0] = 0.005                   # a small torque on the big gear only
for second in range(1, 4):
    while data.time < second:
        mujoco.mj_step(model, data)
    big, small = data.joint("big").qpos[0], data.joint("small").qpos[0]
    print(f"t={data.time:.1f} s  big {np.degrees(big):7.1f} deg   small {np.degrees(small):7.1f} deg"
          f"   ratio {small / big:.3f}")
