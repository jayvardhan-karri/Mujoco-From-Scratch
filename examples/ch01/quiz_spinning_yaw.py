# Chapter 1 quiz: spin a body about z at 1 rad/s (no gravity) and read its yaw from the quaternion.
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="drone">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
data.qvel[5] = 1.0                       # free joint qvel = [vx, vy, vz, wx, wy, wz]; wz = 1 rad/s

for _ in range(500):                     # 1 s
    mujoco.mj_step(model, data)

q = data.qpos[3:7]                                       # MuJoCo [w, x, y, z]
yaw = Rotation.from_quat(q, scalar_first=True).as_euler("ZYX", degrees=True)[0]
x, y, z, w = q[1], q[2], q[3], q[0]                      # ROS order (x, y, z, w)
print(f"quaternion [w,x,y,z] = {q.round(4)}")
print(f"ROS Quaternion       = x={x:.4f} y={y:.4f} z={z:.4f} w={w:.4f}")
print(f"yaw after {data.time:.1f} s = {yaw:.2f} deg (expected {np.degrees(1.0):.2f})")
