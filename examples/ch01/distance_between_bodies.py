# Vector maths on real MuJoCo data: how far is the drone from its goal, and in which direction?
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <body name="drone" pos="1 2 1.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02"/>
    </body>
    <body name="goal" pos="4 6 1.5">
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

p_drone = data.body("drone").xpos
p_goal = data.body("goal").xpos
error = p_goal - p_drone                      # vector from drone to goal
distance = np.linalg.norm(error)
direction = error / distance                  # unit vector
print("error vector :", error)
print("distance     :", distance, "m")
print("direction    :", direction)
print("velocity cmd :", 0.5 * direction, "m/s  (fly at 0.5 m/s towards the goal)")
