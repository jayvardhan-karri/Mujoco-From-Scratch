"""The #1 bridge bug: copying a MuJoCo quaternion into a ROS message without reordering.

SciPy, like ROS, stores quaternions scalar-LAST (x, y, z, w), so it shows what ROS would think.
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from bridge_core import quat_wxyz_to_xyzw

q_mj = np.zeros(4)
mujoco.mju_euler2Quat(q_mj, np.radians([0, 0, 90]), "xyz")   # yaw 90 deg, MuJoCo order w,x,y,z
print("MuJoCo quat [w x y z]  :", q_mj.round(4))

wrong = list(q_mj)                    # BUG: copied as-is into x, y, z, w
right = quat_wxyz_to_xyzw(q_mj)       # reordered

for label, q in [("wrong (copied)", wrong), ("right (reordered)", right)]:
    r = Rotation.from_quat(q)         # SciPy expects x, y, z, w -- just like ROS
    print(f"{label:18s} x,y,z,w={np.round(q, 4)}  euler xyz (deg) = {r.as_euler('xyz', degrees=True).round(1)}")
