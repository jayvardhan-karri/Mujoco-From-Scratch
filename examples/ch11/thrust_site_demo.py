"""One rotor on a site: what force and torque does a site actuator create?"""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="frame" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02" mass="1"/>
      <site name="rotor" pos="0.2 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="thrust" site="rotor" gear="0 0 1 0 0 -0.016"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

data.ctrl[0] = 2.0              # ask for 2 N of thrust
mujoco.mj_forward(model, data)  # compute forces without stepping

f = data.qfrc_actuator          # generalized force on the free joint
print("force  (world frame):", f[:3])
print("torque (body frame): ", f[3:])

# tilt the frame 30 degrees about x: the thrust tilts with it
mujoco.mju_axisAngle2Quat(data.qpos[3:7], [1, 0, 0], np.radians(30))
mujoco.mj_forward(model, data)
print("tilted force (world):", data.qfrc_actuator[:3].round(3))
