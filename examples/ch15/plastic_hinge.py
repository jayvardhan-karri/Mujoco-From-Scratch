"""MuJoCo 4.0 elasto-plasticity: a joint spring that 'bends for good' past a yield angle.

Two identical hinges with a spring (stiffness) pulling them back to 0 degrees. We twist both
to 60 degrees with a motor, then let go. Only the plastic one stays permanently bent.
"""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="elastic">
      <joint name="elastic" type="hinge" stiffness="2" damping="0.2"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" mass=".1"/>
    </body>
    <body name="plastic" pos="0 .2 0">
      <joint name="plastic" type="hinge" stiffness="2" damping="0.2" springyield="20"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" mass=".1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="elastic" kp="20" dampratio="1"/>
    <position joint="plastic" kp="20" dampratio="1"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
print("springyield (rad):", np.round(model.jnt_springyield, 3), " plastic state size:", model.nplastic)

data.ctrl[:] = np.radians(60)            # 1) bend both joints to 60 degrees
while data.time < 2.0:
    mujoco.mj_step(model, data)
print("while held :", np.round(np.degrees(data.qpos), 1), "deg")

model.actuator_gainprm[:, 0] = 0         # 2) switch the motors off (kp = 0) and let go
model.actuator_biasprm[:, 1:3] = 0
while data.time < 6.0:
    mujoco.mj_step(model, data)
print("released   :", np.round(np.degrees(data.qpos), 1), "deg")
print("spring rest angle stored in data.plastic:", np.round(np.degrees(data.plastic), 1), "deg")
