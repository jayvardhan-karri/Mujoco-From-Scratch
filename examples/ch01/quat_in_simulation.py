# Set a free body's orientation from roll/pitch/yaw, then read it back in several forms.
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

XML = """
<mujoco>
  <worldbody>
    <body name="drone" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

# Yaw 30 deg, then pitch 10 deg, then roll 5 deg (intrinsic z-y-x = the usual roll/pitch/yaw).
q = np.zeros(4)
mujoco.mju_euler2Quat(q, np.radians([30.0, 10.0, 5.0]), "zyx")
data.qpos[3:7] = q                       # a free joint's orientation lives in qpos[3:7], [w, x, y, z]
mujoco.mj_forward(model, data)

print("qpos quaternion [w,x,y,z]:", data.qpos[3:7].round(4))
print("xquat           [w,x,y,z]:", data.body("drone").xquat.round(4))
print("xmat:\n", data.body("drone").xmat.reshape(3, 3).round(4))

r = Rotation.from_quat(data.body("drone").xquat, scalar_first=True)
print("back to yaw/pitch/roll (deg):", r.as_euler("ZYX", degrees=True).round(4))

x, y, z, w = r.as_quat()                 # SciPy default order = ROS geometry_msgs order
print(f"for a ROS Quaternion message: x={x:.4f} y={y:.4f} z={z:.4f} w={w:.4f}")
