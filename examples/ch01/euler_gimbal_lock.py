# Euler angles: one convention, and the gimbal-lock problem.
import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_matrix(roll, pitch, yaw):
    """Aerospace / ROS convention: yaw about z, then pitch about the new y, then roll about the new x."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


d = np.radians
R1 = rpy_to_matrix(d(10), d(20), d(30))
print("roll=10, pitch=20, yaw=30:\n", R1.round(3))

# Gimbal lock: at pitch = 90 deg, roll and yaw turn about the same axis.
A = rpy_to_matrix(d(40), d(90), d(10))
B = rpy_to_matrix(d(30), d(90), d(0))
C = rpy_to_matrix(d(0), d(90), d(-30))
print("A == B ?", np.allclose(A, B), "  A == C ?", np.allclose(A, C))
print("(roll, yaw) = (40, 10), (30, 0) and (0, -30) all give the same orientation")
