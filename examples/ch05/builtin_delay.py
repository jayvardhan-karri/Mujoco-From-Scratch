"""MuJoCo 4.1's built-in delays: nsample + delay on sensors and actuators."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="slider" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <!-- a 10-slot history of ctrl; the force uses ctrl from 0.01 s ago -->
    <motor name="push" joint="slider" nsample="10" delay="0.01"/>
  </actuator>
  <sensor>
    <jointpos name="x_now"  joint="slider"/>
    <jointpos name="x_late" joint="slider" nsample="20" delay="0.02"/>
  </sensor>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
print("history buffer size (nhistory):", model.nhistory)

data.qvel[0] = 1.0                               # slide at 1 m/s
x_now = []
for step in range(40):
    data.ctrl[0] = 5.0 if step >= 10 else 0.0    # command a push at step 10 (t = 0.02 s)
    mujoco.mj_step(model, data)
    x_now.append(data.sensor("x_now").data[0])
    if step in (10, 14, 15, 39):
        print(f"step {step:2d}: ctrl {data.ctrl[0]}, applied force {data.actuator_force[0]}")

x_late = data.sensor("x_late").data[0]
print(f"x_late now = {x_late:.4f};  x_now 10 steps ago = {x_now[-11]:.4f}")
