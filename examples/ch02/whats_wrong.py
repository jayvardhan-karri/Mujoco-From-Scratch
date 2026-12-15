"""The broken models from the chapter 2 quiz. Usage: whats_wrong.py A|B|C"""
import sys

import mujoco

MODELS = {
    "A": """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="crate" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.2 0.2"/>
    </body>
  </worldbody>
</mujoco>""",
    "B": """
<mujoco>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0  0.5 0 0" size="0.03"/>
      <body name="gripper" pos="0.5 0 0">
        <freejoint/>
        <geom type="box" size="0.05 0.05 0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>""",
    "C": """
<mujoco>
  <worldbody>
    <body name="pointer" pos="0 0 1">
      <joint type="hinge" axis="0 0 1"/>
      <site name="tip" pos="0.3 0 0"/>
    </body>
  </worldbody>
</mujoco>""",
}

try:
    mujoco.MjModel.from_xml_string(MODELS[sys.argv[1]])
    print("compiled without errors")
except ValueError as err:
    print(err)
