# check_site: skip   (needs ROS 2 Jazzy + rclpy on Ubuntu; sketch, not executed by the author)
"""Lesson 13.4: sketch of running the trained hover policy inside a ROS 2 node.

Subscribes to odometry and IMU, builds the same 18-number observation as DroneHoverEnv,
runs the policy at 50 Hz and publishes 4 motor commands. Topic names and message choices are
placeholders: adapt them to your drone's stack (e.g. PX4's ROS 2 interface).
"""
import pickle

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu
from stable_baselines3 import PPO
from std_msgs.msg import Float32MultiArray

RUN = "runs/hover_residual"
HOVER_THRUST = 3.2496                     # N per motor, from the X2 'hover' keyframe


class HoverPolicyNode(Node):
    def __init__(self):
        super().__init__("hover_policy")
        self.policy = PPO.load(f"{RUN}/best_model", device="cpu")
        with open(f"{RUN}/best_vecnormalize.pkl", "rb") as f:   # VecNormalize object
            self.obs_rms = pickle.load(f).obs_rms               # running mean / variance
        self.target = np.array([0.0, 0.0, 1.0])
        self.odom, self.imu = None, None
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(Imu, "imu", self.on_imu, 10)
        self.pub = self.create_publisher(Float32MultiArray, "motor_thrusts", 10)
        self.create_timer(0.02, self.on_timer)          # 50 Hz, same as the env's dt

    def on_odom(self, msg):
        self.odom = msg

    def on_imu(self, msg):
        self.imu = msg

    def observation(self):                             # must match DroneHoverEnv._get_obs()
        p, q = self.odom.pose.pose.position, self.odom.pose.pose.orientation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()   # scipy order: x, y, z, w
        v = self.odom.twist.twist.linear          # Odometry twist is in the BODY frame...
        v_world = R @ np.array([v.x, v.y, v.z])  # ...but the env used world-frame velocity
        w = self.imu.angular_velocity             # body frame, like the MuJoCo gyro
        pos_err = self.target - np.array([p.x, p.y, p.z])
        return np.concatenate([pos_err, v_world, R.ravel(), [w.x, w.y, w.z]])

    def on_timer(self):
        if self.odom is None or self.imu is None:
            return
        obs = self.observation()
        obs = np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8), -10, 10)
        action, _ = self.policy.predict(obs, deterministic=True)
        thrust = HOVER_THRUST * (1.0 + 0.8 * np.clip(action, -1, 1))   # residual mapping
        self.pub.publish(Float32MultiArray(data=thrust.astype(np.float32).tolist()))


def main():
    rclpy.init()
    rclpy.spin(HoverPolicyNode())


if __name__ == "__main__":
    main()
