"""A <frame> moves and rotates its children, then disappears (lesson 2.12)."""
import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)

XML = """
<mujoco>
  <worldbody>
    <frame name="shelf" pos="1 0 0.5" euler="0 0 90">
      <geom name="board" type="box" size="0.3 0.1 0.01"/>
      <geom name="book" type="box" size="0.02 0.08 0.1" pos="0.2 0 0.11"/>
      <body name="cup" pos="-0.2 0 0.06">
        <freejoint/>
        <geom type="cylinder" size="0.04 0.05"/>
      </body>
    </frame>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
print("bodies:", model.nbody, " (world + cup: the frame is not a body)")
for name in ["board", "book"]:
    print(f"geom {name:5s} pos = {model.geom(name).pos}  quat = {model.geom(name).quat}")
print(f"body cup   pos = {model.body('cup').pos}  quat = {model.body('cup').quat}")
