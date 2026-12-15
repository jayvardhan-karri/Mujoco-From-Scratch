"""Drone-style thrusters: motor actuators acting on sites."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body name="quad" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02" mass="0.8"/>
      <geom name="rotor1" type="cylinder" pos=" 0.15  0.15 0.03" size="0.06 0.005"
            mass="0.05" contype="0" conaffinity="0"/>
      <geom name="rotor2" type="cylinder" pos="-0.15  0.15 0.03" size="0.06 0.005"
            mass="0.05" contype="0" conaffinity="0"/>
      <geom name="rotor3" type="cylinder" pos="-0.15 -0.15 0.03" size="0.06 0.005"
            mass="0.05" contype="0" conaffinity="0"/>
      <geom name="rotor4" type="cylinder" pos=" 0.15 -0.15 0.03" size="0.06 0.005"
            mass="0.05" contype="0" conaffinity="0"/>
      <site name="t1" pos=" 0.15  0.15 0.03"/>
      <site name="t2" pos="-0.15  0.15 0.03"/>
      <site name="t3" pos="-0.15 -0.15 0.03"/>
      <site name="t4" pos=" 0.15 -0.15 0.03"/>
    </body>
  </worldbody>
  <actuator>
    <!-- gear = [fx fy fz tx ty tz] in the SITE frame: push along the site's +z -->
    <motor name="thrust1" site="t1" gear="0 0 1 0 0 0" ctrlrange="0 6"/>
    <motor name="thrust2" site="t2" gear="0 0 1 0 0 0" ctrlrange="0 6"/>
    <motor name="thrust3" site="t3" gear="0 0 1 0 0 0" ctrlrange="0 6"/>
    <motor name="thrust4" site="t4" gear="0 0 1 0 0 0" ctrlrange="0 6"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

mass = model.body("quad").subtreemass[0]
hover = mass * 9.81 / 4                      # each rotor carries a quarter of the weight
print(f"total mass {mass:.2f} kg -> hover thrust per rotor {hover:.3f} N")

data.ctrl[:] = hover
for _ in range(1000):                        # 2 seconds
    mujoco.mj_step(model, data)
print("after 2 s of hover thrust, z =", np.round(data.qpos[2], 4))

data.ctrl[:] = [hover * 1.05, hover * 1.05, hover * 0.95, hover * 0.95]
for _ in range(250):                         # 0.5 seconds
    mujoco.mj_step(model, data)
print("after uneven thrust, body quat =", np.round(data.qpos[3:7], 3))
