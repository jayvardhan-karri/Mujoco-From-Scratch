"""swarm_controller.py - the chapter-11 flight controller, vectorized over N drones (lesson 16.8).

Same cascade and the same default gains as quadlib.FlightController (lessons 11.3-11.5):
  position P -> velocity PI -> desired acceleration -> thrust + attitude -> rate PI -> torque -> mixer
but every quantity has a leading "drone" dimension: pos is (N, 3), quat is (N, 4), and so on.
One call computes the motor thrusts of all N drones with NumPy - no Python loop over drones.
"""
import numpy as np
from scipy.spatial.transform import Rotation

G = 9.81


class BatchFlightController:
    def __init__(self, n, mass, inertia, A, f_min, f_max, dt=0.004,
                 kp_pos=(1.5, 1.5, 2.0), kp_vel=(4.0, 4.0, 5.0), ki_vel=(0.8, 0.8, 2.0),
                 max_speed=(3.0, 3.0, 1.5), max_tilt_deg=35.0,
                 kp_angle=(8.0, 8.0, 4.0), kp_rate=(20.0, 20.0, 10.0), ki_rate=(5.0, 5.0, 2.0),
                 max_rate=(4.0, 4.0, 2.0), vel_int_limit=1.5):
        """mass, inertia (3x3), A (4x4 allocation matrix): the NOMINAL drone, as in chapter 11."""
        self.dt, self.mass, self.J = dt, mass, np.asarray(inertia)
        self.A_inv = np.linalg.inv(A)
        self.f_min, self.f_max = f_min, f_max
        self.kp_pos, self.kp_vel, self.ki_vel = map(np.array, (kp_pos, kp_vel, ki_vel))
        self.max_speed, self.tan_tilt = np.array(max_speed), np.tan(np.radians(max_tilt_deg))
        self.kp_angle, self.kp_rate, self.ki_rate = map(np.array, (kp_angle, kp_rate, ki_rate))
        self.max_rate = np.array(max_rate)
        self.vel_int_limit = vel_int_limit                   # clamp of the velocity integrator (ch11: 1.5)
        self.vel_integral = np.zeros((n, 3))
        self.rate_integral = np.zeros((n, 3))

    def reset(self, mask):
        """Forget the integrators of the drones where mask is True (after a reset)."""
        self.vel_integral[mask] = 0.0
        self.rate_integral[mask] = 0.0

    def position(self, pos, vel, pos_ref):
        """PositionController.acceleration for all drones (zero vel_ref/acc_ref)."""
        vel_sp = np.clip(self.kp_pos * (pos_ref - pos), -self.max_speed, self.max_speed)
        vel_err = vel_sp - vel
        lim = self.vel_int_limit
        self.vel_integral = np.clip(self.vel_integral + vel_err * self.dt, -lim, lim)
        acc = self.kp_vel * vel_err + self.ki_vel * self.vel_integral
        acc[:, 2] = np.clip(acc[:, 2], -0.7 * G, 0.7 * G)
        horiz = np.linalg.norm(acc[:, :2], axis=1)
        horiz_max = self.tan_tilt * (G + acc[:, 2])
        scale = np.where(horiz > horiz_max, horiz_max / np.maximum(horiz, 1e-12), 1.0)
        acc[:, :2] *= scale[:, None]
        return acc

    def attitude_target(self, acc, yaw, R):
        """thrust_and_attitude: collective thrust (N,) and desired rotation (scipy Rotation)."""
        F = self.mass * (acc + [0.0, 0.0, G])
        z_des = F / np.linalg.norm(F, axis=1, keepdims=True)
        x_yaw = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
        y_des = np.cross(z_des, x_yaw)
        y_des /= np.linalg.norm(y_des, axis=1, keepdims=True)
        x_des = np.cross(y_des, z_des)
        R_des = Rotation.from_matrix(np.stack([x_des, y_des, z_des], axis=2))   # columns
        thrust = np.maximum(np.einsum("ni,ni->n", F, R.as_matrix()[:, :, 2]), 0.0)
        return thrust, R_des

    def torque(self, R, R_des, omega):
        """AttitudeController: angle error -> rate setpoint -> PI on rates -> torque."""
        angle_err = (R.inv() * R_des).as_rotvec()             # = mju_subQuat(quat_des, quat)
        omega_des = np.clip(self.kp_angle * angle_err, -self.max_rate, self.max_rate)
        rate_err = omega_des - omega
        self.rate_integral = np.clip(self.rate_integral + rate_err * self.dt, -0.5, 0.5)
        alpha = self.kp_rate * rate_err + self.ki_rate * self.rate_integral
        J_omega = omega @ self.J.T
        return alpha @ self.J.T + np.cross(omega, J_omega)

    def mix(self, thrust, torque):
        """Mixer.mix for all drones: roll/pitch first, then thrust, then as much yaw as fits."""
        Ai = self.A_inv
        u = Ai[:, 0]                                          # one newton of pure thrust
        f_T = thrust[:, None] * u
        f_rp = torque[:, :2] @ Ai[:, 1:3].T
        f_yaw = torque[:, 2:3] * Ai[:, 3]
        span = self.f_max - self.f_min
        ptp = np.ptp(f_rp, axis=1)
        f_rp *= np.where(ptp > span, span / np.maximum(ptp, 1e-12), 1.0)[:, None]
        f = f_T + f_rp
        c_lo = np.max((self.f_min - f) / u, axis=1)
        c_hi = np.min((self.f_max - f) / u, axis=1)
        f += u * np.minimum(np.maximum(0.0, c_lo), c_hi)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            lim = np.where(f + f_yaw > self.f_max, (self.f_max - f) / f_yaw,
                           np.where(f + f_yaw < self.f_min, (self.f_min - f) / f_yaw, np.inf))
        scale = np.minimum(1.0, lim.min(axis=1))
        f += np.maximum(scale, 0.0)[:, None] * f_yaw
        return np.clip(f, self.f_min, self.f_max)

    def update(self, qpos, qvel, pos_ref, yaw_ref=0.0):
        """Motor thrusts (N, 4) from free-joint states qpos (N, 7), qvel (N, 6)."""
        pos, quat, vel, omega = qpos[:, :3], qpos[:, 3:7], qvel[:, :3], qvel[:, 3:6]
        R = Rotation.from_quat(quat, scalar_first=True)       # MuJoCo order is [w, x, y, z]
        acc = self.position(pos, vel, pos_ref)
        thrust, R_des = self.attitude_target(acc, np.broadcast_to(yaw_ref, len(pos)), R)
        return self.mix(thrust, self.torque(R, R_des, omega))
