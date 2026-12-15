# Chapter 1 quiz: express a world point in a body's frame (and back), using MuJoCo's xpos/xmat.
import mujoco
import numpy as np


def world_to_body(data, body_name, p_world):
    body = data.body(body_name)
    R = body.xmat.reshape(3, 3)
    return R.T @ (np.asarray(p_world) - body.xpos)


def body_to_world(data, body_name, p_body):
    body = data.body(body_name)
    R = body.xmat.reshape(3, 3)
    return R @ np.asarray(p_body) + body.xpos


XML = """
<mujoco>
  <worldbody>
    <body name="drone" pos="1 1 2" euler="0 0 90">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

goal = np.array([1.0, 4.0, 2.0])               # 3 m along world +y from the drone
g_body = world_to_body(data, "drone", goal)
print("goal in drone frame:", g_body.round(6) + 0.0)   # the drone faces +y, so: straight ahead
print("and back to world  :", body_to_world(data, "drone", g_body).round(6) + 0.0)
