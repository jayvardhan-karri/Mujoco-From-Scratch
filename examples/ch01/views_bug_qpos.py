# The classic MuJoCo logging bug: storing data.qpos without copying it.
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <joint name="slide" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

wrong, right = [], []
for step in range(5):
    for _ in range(50):
        mujoco.mj_step(model, data)
    wrong.append(data.qpos)          # BUG: stores a reference to MuJoCo's live array
    right.append(data.qpos.copy())   # FIX: stores a snapshot of the current values

print("wrong:", np.array(wrong).ravel())
print("right:", np.array(right).ravel())
print("all 'wrong' entries are the same object:", all(x is wrong[0] for x in wrong))
print("...and that object is data.qpos itself:", wrong[0] is data.qpos)
