"""ctrlrange clamps the command, forcerange clamps the output force."""
import mujoco

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body>
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor    name="motor" joint="j" ctrlrange="-1 1"/>
    <position name="servo" joint="j" kp="100" ctrlrange="-1.57 1.57" forcerange="-5 5"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
print("ctrllimited :", model.actuator_ctrllimited)
print("forcelimited:", model.actuator_forcelimited)

data.actuator("motor").ctrl = 3.0      # outside [-1, 1]
data.actuator("servo").ctrl = 0.5      # 0.5 rad target, but kp*0.5 = 50 > 5
mujoco.mj_forward(model, data)

print("motor: ctrl =", data.actuator("motor").ctrl, " force =", data.actuator("motor").force)
print("servo: ctrl =", data.actuator("servo").ctrl, " force =", data.actuator("servo").force)
