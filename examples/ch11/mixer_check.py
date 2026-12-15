"""The mixer: allocation matrix A (thrusts -> wrench) and its inverse."""
import numpy as np

import quadlib as ql

model, data = ql.load_quadrotor()
A = ql.allocation_matrix(model)
np.set_printoptions(precision=3, suppress=True)
print("A  (rows: T, tau_x, tau_y, tau_z; columns: motor 1..4)")
print(A)
A_inv = np.linalg.inv(A)
print("A^-1  (rows: motor 1..4)")
print(A_inv)

hover = ql.hover_thrust(model)
weight = 4 * hover
for name, wrench in [("hover", [weight, 0, 0, 0]),
                     ("+0.1 Nm roll", [weight, 0.1, 0, 0]),
                     ("+0.1 Nm pitch", [weight, 0, 0.1, 0]),
                     ("+0.05 Nm yaw", [weight, 0, 0, 0.05])]:
    print(f"{name:14s} -> motor thrusts {A_inv @ wrench} N")
