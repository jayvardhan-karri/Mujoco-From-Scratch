"""Sensor models and small state estimators for lesson 11.7.

  ImuModel           true gyro/accelerometer readings -> noisy, biased readings
  ComplementaryFilter  attitude from gyro + accelerometer (Mahony-style, quaternion)
  PositionFilter     position/velocity from accelerometer + slow position fixes
"""
import mujoco
import numpy as np

G = 9.81


class ImuModel:
    """Adds white noise and a constant bias, like a cheap MEMS IMU."""

    def __init__(self, gyro_noise=0.01, gyro_bias=(0.03, -0.02, 0.01),
                 accel_noise=0.3, accel_bias=(0.05, -0.05, 0.1), seed=0):
        self.rng = np.random.default_rng(seed)          # fixed seed = repeatable runs
        self.gyro_noise, self.accel_noise = gyro_noise, accel_noise   # std. dev. per sample
        self.gyro_bias = np.array(gyro_bias)      # [rad/s]  (0.03 rad/s = 1.7 deg/s)
        self.accel_bias = np.array(accel_bias)    # [m/s^2]

    def read(self, data):
        gyro = data.sensor("gyro").data + self.gyro_bias + self.rng.normal(0, self.gyro_noise, 3)
        accel = data.sensor("accel").data + self.accel_bias + self.rng.normal(0, self.accel_noise, 3)
        return gyro, accel


class ComplementaryFilter:
    """Integrate the gyro (fast, but drifts); nudge towards the accelerometer's
    idea of 'down' (noisy, but does not drift). kp sets how hard we nudge,
    ki slowly learns the gyro bias. Mahony et al. call this the explicit
    complementary filter."""

    def __init__(self, kp=0.5, ki=0.05, quat0=(1, 0, 0, 0)):
        self.kp, self.ki = kp, ki
        self.quat = np.array(quat0, dtype=float)
        self.bias = np.zeros(3)

    def update(self, gyro, accel, dt):
        # where the filter thinks 'up' is, expressed in the body frame
        up_est = np.zeros(3)
        q_inv = self.quat * [1, -1, -1, -1]                # conjugate = inverse
        mujoco.mju_rotVecQuat(up_est, [0.0, 0.0, 1.0], q_inv)
        # at rest (or hovering) the accelerometer measures +g along world 'up'
        up_meas = accel / max(np.linalg.norm(accel), 1e-6)
        correction = np.cross(up_meas, up_est)             # small rotation between them
        self.bias -= self.ki * correction * dt
        omega = gyro - self.bias + self.kp * correction
        mujoco.mju_quatIntegrate(self.quat, omega, dt)     # q <- q * exp(omega dt)
        self.quat /= np.linalg.norm(self.quat)
        return self.quat.copy()


class PositionFilter:
    """Per-axis predictor/corrector (an 'alpha-beta' filter with accelerometer input).

    predict(): integrate the world-frame acceleration at the IMU rate.
    correct(): when a (slow, noisy) position measurement arrives, pull the
    estimate towards it. A Kalman filter does the same with optimal gains.
    """

    def __init__(self, pos0, alpha=0.3, beta=0.1):
        self.pos, self.vel = np.array(pos0, float), np.zeros(3)
        self.alpha, self.beta = alpha, beta

    def predict(self, accel_body, quat, dt):
        acc_world = np.zeros(3)
        mujoco.mju_rotVecQuat(acc_world, accel_body, quat)  # body -> world
        acc_world[2] -= G                                    # remove gravity
        self.pos += self.vel * dt + 0.5 * acc_world * dt**2
        self.vel += acc_world * dt

    def correct(self, measured_pos, dt_since_last, axes=slice(0, 3)):
        residual = measured_pos - self.pos[axes]
        self.pos[axes] += self.alpha * residual
        self.vel[axes] += self.beta * residual / dt_since_last
