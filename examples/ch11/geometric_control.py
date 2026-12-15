"""Geometric tracking control on SE(3) (Lee, Leok & McClamroch 2010), compactly.

Same job as quadlib.FlightController, but the attitude error is computed
directly on rotation matrices: e_R = 1/2 vee(R_d^T R - R^T R_d).
"""
import mujoco
import numpy as np

import quadlib as ql


def vee(S):
    """Inverse of the hat map: skew-symmetric matrix -> 3-vector."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def lee_controller(s, p_ref, v_ref, a_ref, yaw_ref, m, J,
                   kx=9.0, kv=5.0, kR=60.0, kW=12.0):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, s["quat"])
    R = R.reshape(3, 3)
    e_x, e_v = s["pos"] - p_ref, s["vel"] - v_ref
    F = m * (-kx * e_x - kv * e_v + a_ref + [0, 0, ql.G])   # desired force (world)
    b3 = F / np.linalg.norm(F)
    b1c = np.array([np.cos(yaw_ref), np.sin(yaw_ref), 0.0])
    b2 = np.cross(b3, b1c) / np.linalg.norm(np.cross(b3, b1c))
    R_d = np.column_stack([np.cross(b2, b3), b2, b3])
    thrust = F @ R[:, 2]                                     # f = F . (R e3)
    e_R = 0.5 * vee(R_d.T @ R - R.T @ R_d)
    e_W = s["omega"]                                         # we want omega_d = 0
    W = s["omega"]
    torque = J @ (-kR * e_R - kW * e_W) + np.cross(W, J @ W)
    return thrust, torque


model, data = ql.load_quadrotor()
m, J = ql.total_mass(model), ql.body_inertia(model)
mixer = ql.Mixer(ql.allocation_matrix(model), 0.0, 6.0)
p0, p1, T = np.array([0, 0, 1.0]), np.array([3, 2, 2.0]), 3.0
errors = []
while data.time < 5.0:
    s = ql.read_state(data)
    p_ref, v_ref, a_ref = ql.min_jerk(p0, p1, T, data.time)
    thrust, torque = lee_controller(s, p_ref, v_ref, a_ref, np.radians(45), m, J)
    data.ctrl[:] = mixer.mix(thrust, torque)
    mujoco.mj_step(model, data, 2)
    errors.append(np.linalg.norm(s["pos"] - p_ref))
print(f"max tracking error {max(errors)*100:.1f} cm, final error {errors[-1]*100:.2f} cm")
print(f"final yaw {np.degrees(ql.yaw_from_quat(data.sensor('quat').data)):.1f} deg")
