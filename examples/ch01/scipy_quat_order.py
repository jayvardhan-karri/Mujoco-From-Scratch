# SciPy's Rotation uses [x, y, z, w] by default; MuJoCo uses [w, x, y, z]. Mixing them up is silent.
import numpy as np
from scipy.spatial.transform import Rotation

q_mj = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])   # MuJoCo: 90 deg about z, [w, x, y, z]

wrong = Rotation.from_quat(q_mj)                        # BUG: SciPy reads it as [x, y, z, w]
print("wrong :", wrong.as_euler("xyz", degrees=True).round(3), "(roll, pitch, yaw in deg)")

right = Rotation.from_quat(q_mj, scalar_first=True)     # FIX 1: tell SciPy the scalar comes first
print("right :", right.as_euler("xyz", degrees=True).round(3))

right2 = Rotation.from_quat(np.roll(q_mj, -1))          # FIX 2: reorder [w,x,y,z] -> [x,y,z,w]
print("right2:", right2.as_euler("xyz", degrees=True).round(3))

# Going back to MuJoCo order
r = Rotation.from_euler("xyz", [0, 0, 90], degrees=True)
print("as_quat()                 :", r.as_quat().round(6), " <- [x, y, z, w]")
print("as_quat(scalar_first=True):", r.as_quat(scalar_first=True).round(6), " <- [w, x, y, z] for MuJoCo")
print("rotation matrix:\n", right.as_matrix().round(6))
