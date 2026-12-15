"""A motor actuator: ctrl is a torque (times gear)."""
import mujoco

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="wheel">
      <joint name="spin" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size="0.2 0.02" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="spin" gear="10"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

data.ctrl[0] = 0.5                     # our command
for _ in range(500):                   # 1 second at the default 2 ms timestep
    mujoco.mj_step(model, data)

print("ctrl            :", data.ctrl[0])
print("actuator_force  :", data.actuator_force[0])   # gain * ctrl
print("qfrc_actuator   :", data.qfrc_actuator[0])    # gear * actuator_force
print("joint velocity  :", round(data.qvel[0], 3), "rad/s")
print("inertia about z :", model.body_inertia[1][2])
