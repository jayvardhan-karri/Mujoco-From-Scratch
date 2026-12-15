"""A position actuator is a PD controller in disguise."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="arm">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="hinge" kp="20" kv="2"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
np.set_printoptions(precision=3, suppress=True)

print("gaintype:", mujoco.mjtGain(model.actuator_gaintype[0]).name)
print("biastype:", mujoco.mjtBias(model.actuator_biastype[0]).name)
print("gainprm[:3]:", model.actuator_gainprm[0, :3])
print("biasprm[:3]:", model.actuator_biasprm[0, :3])

data.ctrl[0] = 1.0                   # target angle: 1 rad
data.qpos[0] = 0.2                   # current angle
data.qvel[0] = 0.5                   # current velocity
mujoco.mj_forward(model, data)

kp, kv = 20, 2
by_hand = kp * (data.ctrl[0] - data.qpos[0]) - kv * data.qvel[0]
print("MuJoCo force :", data.actuator_force[0])
print("PD by hand   :", by_hand)
