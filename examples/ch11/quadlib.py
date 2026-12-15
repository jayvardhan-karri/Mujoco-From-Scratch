"""quadlib.py - the drone toolbox we build up during chapter 11.

Every function here is explained in a lesson:
  11.2  load_quadrotor, total_mass, hover_thrust, read_state
  11.3  PID
  11.4  allocation_matrix, body_inertia, attitude_error, Mixer, AttitudeController
  11.5  thrust_and_attitude, PositionController, FlightController, min_jerk
  11.6  state_from_freejoint
  11.8  load_quadrotor_in_air
Other scripts in examples/ch11 import it with:  import quadlib as ql
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
G = 9.81  # gravity [m/s^2]


# ---------------------------------------------------------------- 11.2
def load_quadrotor(path=HERE / "quadrotor.xml", keyframe="hover"):
    """Load a drone model and reset it to a keyframe (None = model defaults)."""
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if keyframe is not None:
        mujoco.mj_resetDataKeyframe(model, data, model.key(keyframe).id)
    mujoco.mj_forward(model, data)
    return model, data


def total_mass(model, body="quad"):
    """Mass of the drone body plus everything attached below it [kg]."""
    return float(model.body_subtreemass[model.body(body).id])


def hover_thrust(model, body="quad"):
    """Thrust each rotor must make so that total thrust = weight [N]."""
    return total_mass(model, body) * G / model.nu


def read_state(data):
    """Ground-truth state from the (noise-free) sensors of quadrotor.xml."""
    return {
        "pos": data.sensor("pos").data.copy(),      # world frame [m]
        "vel": data.sensor("linvel").data.copy(),   # world frame [m/s]
        "quat": data.sensor("quat").data.copy(),    # body->world, [w x y z]
        "omega": data.sensor("gyro").data.copy(),   # body frame [rad/s]
    }


# ---------------------------------------------------------------- 11.3
def load_altitude_rig(path=HERE / "quadrotor.xml"):
    """The quadrotor on a vertical rail: free joint replaced by a z slide joint.

    Like a real test stand, it lets us tune altitude control before the
    drone can tip over. qpos[0] is the height of the body origin.
    """
    spec = mujoco.MjSpec.from_file(str(path))
    spec.delete(spec.joint("root"))          # remove the 6-DoF free joint
    body = spec.body("quad")
    body.pos = [0, 0, 0]                      # so that qpos[0] = height
    body.add_joint(name="z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    spec.key("hover").qpos = [1.0]            # the keyframe now has nq = 1
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    mujoco.mj_forward(model, data)
    return model, data


class PID:
    """Textbook PID with output clamping and (optional) anti-windup."""

    def __init__(self, kp, ki, kd, out_min=-np.inf, out_max=np.inf, anti_windup=True):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.anti_windup = anti_windup
        self.integral = 0.0

    def update(self, error, error_rate, dt):
        # tentative output with the integral we would have after this step
        integral = self.integral + error * dt
        out = self.kp * error + self.ki * integral + self.kd * error_rate
        out_clamped = min(max(out, self.out_min), self.out_max)
        # anti-windup ("conditional integration"): keep integrating only if the
        # output is not saturated, or if the error pulls it out of saturation
        saturated = out != out_clamped
        if not self.anti_windup or not saturated or np.sign(error) != np.sign(out):
            self.integral = integral
        return out_clamped


# ---------------------------------------------------------------- 11.4
def allocation_matrix(model, body="quad"):
    """4 x nu matrix A so that  [T, tau_x, tau_y, tau_z] = A @ thrusts.

    T is the total thrust along body z, tau the torque about the centre of
    mass in the body frame. Built from the actuator sites and gears, so it
    works for any rotor layout (our quad, the Skydio X2, a hexacopter...).
    """
    b = model.body(body).id
    A = np.zeros((4, model.nu))
    for i in range(model.nu):
        site = model.actuator_trnid[i, 0]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.site_quat[site])   # site frame -> body frame
        R = R.reshape(3, 3)
        gear = model.actuator_gear[i]
        force = R @ gear[:3]                              # per unit ctrl
        arm = model.site_pos[site] - model.body_ipos[b]   # from centre of mass
        torque = np.cross(arm, force) + R @ gear[3:]
        A[:, i] = [force[2], *torque]
    return A


def body_inertia(model, body="quad"):
    """3x3 inertia tensor about the centre of mass, in the body frame."""
    b = model.body(body).id
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.body_iquat[b])
    R = R.reshape(3, 3)
    return R @ np.diag(model.body_inertia[b]) @ R.T


def attitude_error(quat, quat_des):
    """Rotation vector (axis * angle, body frame) that turns quat into quat_des."""
    err = np.zeros(3)
    mujoco.mju_subQuat(err, quat_des, quat)   # quat * exp(err) = quat_des
    return err


class Mixer:
    """Turns [T, tau] into rotor thrusts, respecting 0 <= f <= f_max.

    Priority when motors saturate: roll/pitch first, then total thrust,
    and yaw gets whatever authority is left (like PX4's mixer).
    """

    def __init__(self, A, f_min, f_max):
        self.A_inv = np.linalg.inv(A)
        self.f_min, self.f_max = f_min, f_max

    def mix(self, thrust, torque):
        f_T = self.A_inv @ [thrust, 0, 0, 0]
        f_rp = self.A_inv @ [0, torque[0], torque[1], 0]
        f_yaw = self.A_inv @ [0, 0, 0, torque[2]]
        u = self.A_inv @ [1, 0, 0, 0]          # "one newton of pure thrust"
        span = self.f_max - self.f_min
        # 1) roll/pitch alone needs more spread than the motors have -> scale it
        if np.ptp(f_rp) > span:
            f_rp *= span / np.ptp(f_rp)
        # 2) shift the collective thrust up/down so roll/pitch fits
        f = f_T + f_rp
        c_lo = np.max((self.f_min - f) / u)
        c_hi = np.min((self.f_max - f) / u)
        f = f + u * np.clip(0.0, c_lo, c_hi)
        # 3) add as much of the yaw command as still fits (0..100 %)
        scale = 1.0
        for fi, yi in zip(f, f_yaw):
            if fi + yi > self.f_max:
                scale = min(scale, (self.f_max - fi) / yi)
            elif fi + yi < self.f_min:
                scale = min(scale, (self.f_min - fi) / yi)
        f = f + max(scale, 0.0) * f_yaw
        return np.clip(f, self.f_min, self.f_max)


class AttitudeController:
    """Cascaded attitude control: angle error -> desired body rates -> torque."""

    def __init__(self, inertia, kp_angle=(8.0, 8.0, 4.0), kp_rate=(20.0, 20.0, 10.0),
                 ki_rate=(5.0, 5.0, 2.0), max_rate=(4.0, 4.0, 2.0)):
        self.J = inertia
        self.kp_angle = np.array(kp_angle)   # [1/s]
        self.kp_rate = np.array(kp_rate)     # [1/s]
        self.ki_rate = np.array(ki_rate)     # [1/s^2]
        self.max_rate = np.array(max_rate)   # [rad/s]
        self.rate_integral = np.zeros(3)

    def torque(self, quat, omega, quat_des, dt):
        return self.torque_from_error(attitude_error(quat, quat_des), omega, dt)

    def torque_from_error(self, angle_error, omega, dt):
        # outer loop (P): angle error -> desired angular velocity
        omega_des = self.kp_angle * angle_error
        omega_des = np.clip(omega_des, -self.max_rate, self.max_rate)
        # inner loop (PI): rate error -> desired angular acceleration
        rate_err = omega_des - omega
        self.rate_integral = np.clip(self.rate_integral + rate_err * dt, -0.5, 0.5)
        alpha = self.kp_rate * rate_err + self.ki_rate * self.rate_integral
        # torque = J * alpha, plus the gyroscopic term omega x (J omega)
        return self.J @ alpha + np.cross(omega, self.J @ omega)


# ---------------------------------------------------------------- 11.5
def thrust_and_attitude(acc_des, yaw_des, mass, quat):
    """Desired acceleration (world) + yaw -> (collective thrust, desired quat).

    The rotors can only push along body z, so the body z axis must point
    along  F = m (acc_des + g e_z).
    """
    F = mass * (np.asarray(acc_des) + [0.0, 0.0, G])
    z_des = F / np.linalg.norm(F)
    x_yaw = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0])  # heading we want
    y_des = np.cross(z_des, x_yaw)
    y_des /= np.linalg.norm(y_des)
    x_des = np.cross(y_des, z_des)
    R_des = np.column_stack([x_des, y_des, z_des])
    quat_des = np.zeros(4)
    mujoco.mju_mat2Quat(quat_des, R_des.flatten())
    # project F on the *current* body z axis: tilted thrust is wasted thrust
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    thrust = max(F @ R.reshape(3, 3)[:, 2], 0.0)
    return thrust, quat_des


class PositionController:
    """PX4-style cascade: position error -> velocity setpoint -> acceleration.

    Outer loop:  v_sp = kp_pos * (p_ref - p) + v_ref      (clamped to max speed)
    Inner loop:  a    = kp_vel * (v_sp - v) + ki_vel * integral + a_ref
    The result is a desired acceleration in the world frame, tilt-limited.
    """

    def __init__(self, kp_pos=(1.5, 1.5, 2.0), kp_vel=(4.0, 4.0, 5.0), ki_vel=(0.8, 0.8, 2.0),
                 max_speed=(3.0, 3.0, 1.5), max_tilt_deg=35.0, use_integral=True):
        self.kp_pos, self.kp_vel = np.array(kp_pos), np.array(kp_vel)
        self.ki_vel = np.array(ki_vel) if use_integral else np.zeros(3)
        self.max_speed = np.array(max_speed)
        self.tan_tilt = np.tan(np.radians(max_tilt_deg))
        self.integral = np.zeros(3)

    def acceleration(self, pos, vel, pos_ref, vel_ref=(0, 0, 0), acc_ref=(0, 0, 0), dt=0.004):
        vel_sp = self.kp_pos * (np.asarray(pos_ref) - pos)
        vel_sp = np.clip(vel_sp, -self.max_speed, self.max_speed) + np.asarray(vel_ref)
        vel_err = vel_sp - vel
        self.integral = np.clip(self.integral + vel_err * dt, -1.5, 1.5)
        acc = self.kp_vel * vel_err + self.ki_vel * self.integral + np.asarray(acc_ref)
        acc[2] = np.clip(acc[2], -0.7 * G, 0.7 * G)
        # limit the horizontal part so the drone never tilts more than max_tilt
        horiz = np.linalg.norm(acc[:2])
        horiz_max = self.tan_tilt * (G + acc[2])
        if horiz > horiz_max:
            acc[:2] *= horiz_max / horiz
        return acc


class FlightController:
    """Everything from 11.3-11.5 in one object: position -> attitude -> mixer.

    Works for any model whose rotors are site actuators on `body`
    (our quadrotor, the Skydio X2, ...). Call update() at the control rate.
    """

    def __init__(self, model, body="quad", dt=0.004, **position_gains):
        self.dt = dt
        self.mass = total_mass(model, body)
        f_min, f_max = model.actuator_ctrlrange[0]
        self.mixer = Mixer(allocation_matrix(model, body), f_min, f_max)
        self.attitude = AttitudeController(body_inertia(model, body))
        self.position = PositionController(**position_gains)

    def update(self, state, pos_ref, vel_ref=(0, 0, 0), acc_ref=(0, 0, 0), yaw_ref=0.0):
        acc = self.position.acceleration(state["pos"], state["vel"], pos_ref,
                                         vel_ref, acc_ref, self.dt)
        thrust, quat_des = thrust_and_attitude(acc, yaw_ref, self.mass, state["quat"])
        torque = self.attitude.torque(state["quat"], state["omega"], quat_des, self.dt)
        return self.mixer.mix(thrust, torque)


def state_from_freejoint(data):
    """Ground-truth state straight from qpos/qvel, for models without our sensors.

    Assumes the drone's free joint is the model's first joint (qpos[0:7]).
    Note: this is the body *origin*, which need not be the centre of mass.
    """
    q, v = data.qpos[:7], data.qvel[:6]
    return {"pos": q[:3].copy(), "quat": q[3:7].copy(),
            "vel": v[:3].copy(),        # free joint: linear velocity in world frame
            "omega": v[3:6].copy()}     # free joint: angular velocity in body frame


# ---------------------------------------------------------------- 11.8
def load_quadrotor_in_air(model_type="ellipsoid", path=HERE / "quadrotor.xml"):
    """quadrotor.xml with air: density/viscosity on, optionally ellipsoid drag.

    model_type: "none" (vacuum), "inertia" (MuJoCo's default box model) or
    "ellipsoid" (per-geom model, same as fluidshape="ellipsoid" in XML).
    Returns (model, data) reset to the hover keyframe.
    """
    spec = mujoco.MjSpec.from_file(str(path))
    if model_type != "none":
        spec.option.density = 1.225        # air at sea level [kg/m^3]
        spec.option.viscosity = 1.8e-5     # air [Pa s]
    if model_type == "ellipsoid":
        airframe = ["hub", "battery"] + [f"arm{i}" for i in range(1, 5)] + [f"motor{i}" for i in range(1, 5)]
        for name in airframe:
            spec.geom(name).fluid_ellipsoid = 1    # XML: fluidshape="ellipsoid"
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    mujoco.mj_forward(model, data)
    return model, data


def min_jerk(p0, p1, duration, t):
    """Minimum-jerk path from p0 to p1 (rest to rest). Returns pos, vel, acc."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    s = np.clip(t / duration, 0.0, 1.0)
    shape = 10 * s**3 - 15 * s**4 + 6 * s**5            # goes 0 -> 1
    dshape = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration
    ddshape = (60 * s - 180 * s**2 + 120 * s**3) / duration**2
    if t >= duration:
        dshape = ddshape = 0.0
    return p0 + (p1 - p0) * shape, (p1 - p0) * dshape, (p1 - p0) * ddshape


def yaw_from_quat(quat):
    """Heading angle (rotation about world z) of a [w x y z] quaternion."""
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def euler_from_quat(quat):
    """Roll, pitch, yaw (ZYX convention) in radians, for plotting only."""
    w, x, y, z = quat
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return np.array([roll, pitch, yaw_from_quat(quat)])


def quat_from_euler(roll, pitch, yaw):
    """[w x y z] quaternion from ZYX Euler angles in radians."""
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, [roll, pitch, yaw], "XYZ")
    return q
