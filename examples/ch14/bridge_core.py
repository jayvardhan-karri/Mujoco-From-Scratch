"""MuJoCo side of a MuJoCo <-> ROS 2 bridge. Pure Python: NO ROS imports.

Everything in this file runs (and is tested) on Windows without ROS.
The ROS 2 nodes in arm_bridge_node.py and drone_bridge_node.py only
translate the plain Python values returned here into ROS messages.
"""
import mujoco
import numpy as np


# ---------------------------------------------------------------- helpers
def quat_wxyz_to_xyzw(q):
    """MuJoCo stores quaternions as [w, x, y, z]; ROS messages use x, y, z, w."""
    w, x, y, z = q
    return [float(x), float(y), float(z), float(w)]


def quat_xyzw_to_wxyz(q):
    """The opposite direction: a ROS (x, y, z, w) quaternion -> MuJoCo [w, x, y, z]."""
    x, y, z, w = q
    return [float(w), float(x), float(y), float(z)]


def sim_time_to_stamp(t):
    """Split a time in seconds into (sec, nanosec), the two fields of builtin_interfaces/Time."""
    total_ns = int(round(t * 1e9))
    return total_ns // 1_000_000_000, total_ns % 1_000_000_000


class _SimBase:
    """Loading, fixed-rate stepping and command clipping shared by both sims."""

    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self._target_time = 0.0

    @property
    def time(self):
        return float(self.data.time)

    def advance(self, duration):
        """Step until simulated time has advanced by `duration` seconds (no drift)."""
        self._target_time += duration
        dt = self.model.opt.timestep
        n = 0
        while self.data.time < self._target_time - 0.5 * dt:
            mujoco.mj_step(self.model, self.data)
            n += 1
        return n

    def set_ctrl(self, values):
        """Copy commands into data.ctrl, checking the length and clipping to ctrlrange."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.model.nu,):
            raise ValueError(f"expected {self.model.nu} commands, got shape {values.shape}")
        lo, hi = self.model.actuator_ctrlrange.T
        limited = self.model.actuator_ctrllimited.astype(bool)
        self.data.ctrl[:] = np.where(limited, np.clip(values, lo, hi), values)


# ---------------------------------------------------------------- robot arm
class ArmSim(_SimBase):
    """A fixed-base robot whose joints are all hinges or slides (one number each)."""

    def __init__(self, xml_path):
        super().__init__(xml_path)
        m = self.model
        one_dof = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        joints = [j for j in range(m.njnt) if m.jnt_type[j] in one_dof]
        self.joint_names = [m.joint(j).name for j in joints]
        self._qadr = [int(m.jnt_qposadr[j]) for j in joints]
        self._dadr = [int(m.jnt_dofadr[j]) for j in joints]
        self.actuator_names = [m.actuator(i).name for i in range(m.nu)]
        mujoco.mj_forward(m, self.data)

    def joint_state(self):
        """Plain-Python version of sensor_msgs/JointState (minus the header)."""
        d = self.data
        return {
            "name": list(self.joint_names),
            "position": [float(d.qpos[a]) for a in self._qadr],
            "velocity": [float(d.qvel[a]) for a in self._dadr],
            "effort": [float(d.qfrc_actuator[a]) for a in self._dadr],
        }


# ---------------------------------------------------------------- drone
class DroneSim(_SimBase):
    """A free-flying body (e.g. Menagerie's Skydio X2) with an IMU site."""

    def __init__(self, xml_path, body="x2", keyframe="hover",
                 gyro="body_gyro", accel="body_linacc", quat="body_quat"):
        super().__init__(xml_path)
        m, d = self.model, self.data
        if keyframe is not None:
            mujoco.mj_resetDataKeyframe(m, d, m.key(keyframe).id)
        self._target_time = float(d.time)
        self.body_id = m.body(body).id
        self._sensors = {"gyro": gyro, "accel": accel, "quat": quat}
        mujoco.mj_forward(m, d)

    def odometry(self):
        """Plain-Python nav_msgs/Odometry: pose in the world, twist in the BODY frame."""
        m, d, b = self.model, self.data, self.body_id
        vel = np.zeros(6)  # [angular(3), linear(3)], body frame because flg_local=1
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 1)
        return {
            "position": [float(v) for v in d.xpos[b]],
            "orientation_xyzw": quat_wxyz_to_xyzw(d.xquat[b]),
            "linear_velocity_body": [float(v) for v in vel[3:]],
            "angular_velocity_body": [float(v) for v in vel[:3]],
        }

    def imu(self):
        """Plain-Python sensor_msgs/Imu, read from the model's sensors."""
        s = {k: self.data.sensor(name).data for k, name in self._sensors.items()}
        return {
            "orientation_xyzw": quat_wxyz_to_xyzw(s["quat"]),
            "angular_velocity": [float(v) for v in s["gyro"]],
            "linear_acceleration": [float(v) for v in s["accel"]],
        }
