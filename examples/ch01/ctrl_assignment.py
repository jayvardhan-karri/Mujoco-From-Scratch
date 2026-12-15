# Writing into MuJoCo's arrays: what works, and the traps.
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="hinge"/>
    <motor name="m2" joint="hinge"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
original = data.ctrl                       # remember the array object MuJoCo gave us

data.ctrl[:] = [0.5, -0.5]                 # 1. slice assignment: writes INTO the array
print("1.", data.ctrl)

data.ctrl[0] = 2.0                         # 2. element assignment: also in place
print("2.", data.ctrl)

data.ctrl = np.array([3.0, 4.0])           # 3. whole-attribute assignment: MuJoCo copies the values in
print("3.", data.ctrl, "| still the same array object:", data.ctrl is original)

ctrl = data.ctrl                           # 4. TRAP: rebinding a local name changes nothing in data
ctrl = np.array([7.0, 7.0])
print("4.", data.ctrl)

u = data.ctrl.copy()                       # 5. TRAP: editing a copy changes nothing in data
u[:] = 9.0
print("5.", data.ctrl)

try:                                       # 6. the size must match model.nu
    data.ctrl = [1.0, 2.0, 3.0]
except ValueError as err:
    print("6. ValueError:", err)
