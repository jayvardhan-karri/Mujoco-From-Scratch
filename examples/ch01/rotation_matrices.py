import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


Rz = rot_z(np.radians(90))
v = np.array([1.0, 0.0, 0.0])
print("Rz(90) @ x-axis =", (Rz @ v).round(6))          # x turns into y

# The columns of R are the body's axes written in world coordinates.
print("columns of Rz(90):\n", Rz.round(6))

# A rotation matrix is orthonormal: R^T R = I, and det(R) = +1
print("R^T R = I ?", np.allclose(Rz.T @ Rz, np.eye(3)), "  det =", round(np.linalg.det(Rz), 6))

# Order matters: rotating about x then z is not the same as z then x.
Rx = rot_x(np.radians(90))
a = Rz @ Rx @ v
b = Rx @ Rz @ v
print("Rz @ Rx @ v =", a.round(6), "   Rx @ Rz @ v =", b.round(6))

# Undo a rotation with the transpose
w = Rz @ v
print("Rz.T @ (Rz @ v) =", (Rz.T @ w).round(6))
