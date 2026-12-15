# Quaternions with MuJoCo's own helper functions. MuJoCo order: [w, x, y, z].
import mujoco
import numpy as np

# 1. Axis-angle -> quaternion: 90 degrees about +z
q_yaw = np.zeros(4)
mujoco.mju_axisAngle2Quat(q_yaw, np.array([0.0, 0.0, 1.0]), np.radians(90))
print("90 deg about z  :", q_yaw.round(6))          # [cos 45, 0, 0, sin 45]

# 2. Euler angles -> quaternion ("xyz" = intrinsic x, then y, then z, like MJCF's default)
q_euler = np.zeros(4)
mujoco.mju_euler2Quat(q_euler, np.radians([0.0, 0.0, 90.0]), "xyz")
print("euler 0 0 90    :", q_euler.round(6))        # same rotation, same quaternion

# 3. Quaternion -> rotation matrix (MuJoCo fills 9 numbers, row by row)
mat = np.zeros(9)
mujoco.mju_quat2Mat(mat, q_yaw)
print("as a matrix:\n", mat.reshape(3, 3).round(6))

# 4. Rotate a vector
v = np.zeros(3)
mujoco.mju_rotVecQuat(v, np.array([1.0, 0.0, 0.0]), q_yaw)
print("x-axis rotated  :", v.round(6) + 0.0)   # + 0.0 turns -0.0 into 0.0

# 5. Compose rotations: first q_yaw, then 90 deg about the NEW x axis -> q_yaw * q_roll
q_roll = np.zeros(4)
mujoco.mju_axisAngle2Quat(q_roll, np.array([1.0, 0.0, 0.0]), np.radians(90))
q_total = np.zeros(4)
mujoco.mju_mulQuat(q_total, q_yaw, q_roll)
print("yaw then roll   :", q_total.round(6))

# 6. q and -q are the same rotation; the inverse (conjugate) undoes a rotation
mujoco.mju_rotVecQuat(v, np.array([1.0, 0.0, 0.0]), -q_yaw)
print("rotated by -q   :", v.round(6) + 0.0)
q_inv = np.zeros(4)
mujoco.mju_negQuat(q_inv, q_yaw)
print("inverse of q    :", q_inv.round(6) + 0.0)
print("identity        :", np.array([1.0, 0, 0, 0]), "norm of q_total:", np.linalg.norm(q_total))
