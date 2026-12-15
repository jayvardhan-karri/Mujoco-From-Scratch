# Check our frame maths against MuJoCo: compute a site's world position by hand.
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="2 1 0" euler="0 0 90">
      <geom type="box" size="0.3 0.2 0.1"/>
      <site name="camera" pos="1 0 0.5"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)                 # compute world positions/orientations

t = data.body("base").xpos                     # body origin in the world frame
R = data.body("base").xmat.reshape(3, 3)       # body orientation: stored as 9 numbers, row by row
p_site_local = model.site("camera").pos        # site position in the body frame (from the XML)

print("R =\n", R.round(6))
print("by hand :", (R @ p_site_local + t).round(6))
print("MuJoCo  :", data.site("camera").xpos.round(6))

# World -> body: where is a goal at the world origin, as seen from the base?
goal_world = np.zeros(3)
print("goal in base frame:", (R.T @ (goal_world - t)).round(6))
