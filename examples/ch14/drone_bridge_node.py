# check_site: skip  (needs rclpy = ROS 2 Jazzy on Ubuntu 24.04)
# NOT EXECUTED BY THE AUTHOR: written against the ROS 2 Jazzy rclpy API.
"""MuJoCo <-> ROS 2 bridge for a quadrotor (Menagerie Skydio X2).

Publishes  /clock  rosgraph_msgs/msg/Clock
           /odom   nav_msgs/msg/Odometry   (pose in 'odom', twist in 'base_link')
           /imu    sensor_msgs/msg/Imu     (frame 'base_link')
           tf      odom -> base_link
Subscribes /motor_thrusts std_msgs/msg/Float64MultiArray  (4 thrusts in newtons)
"""
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster

from bridge_core import DroneSim, sim_time_to_stamp

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"


def stamp(t):
    sec, nanosec = sim_time_to_stamp(t)
    return Time(sec=sec, nanosec=nanosec)


def set_xyz(vec_msg, values):
    vec_msg.x, vec_msg.y, vec_msg.z = (float(v) for v in values)


def set_quat(q_msg, xyzw):
    q_msg.x, q_msg.y, q_msg.z, q_msg.w = (float(v) for v in xyzw)


class DroneBridge(Node):
    def __init__(self):
        super().__init__("mujoco_drone_bridge")
        self.sim = DroneSim(MENAGERIE / "skydio_x2" / "scene.xml")
        self.period = self.sim.model.opt.timestep  # X2 model: 0.01 s -> 100 Hz
        self.pending_cmd = None

        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.imu_pub = self.create_publisher(Imu, "/imu", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Float64MultiArray, "/motor_thrusts", self.on_command, 10)
        self.create_timer(self.period, self.on_tick)

    def on_command(self, msg):
        if len(msg.data) == 4:
            self.pending_cmd = list(msg.data)

    def on_tick(self):
        if self.pending_cmd is not None:
            self.sim.set_ctrl(self.pending_cmd)
            self.pending_cmd = None
        self.sim.advance(self.period)
        now = stamp(self.sim.time)
        self.clock_pub.publish(Clock(clock=now))

        o = self.sim.odometry()
        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        set_xyz(odom.pose.pose.position, o["position"])
        set_quat(odom.pose.pose.orientation, o["orientation_xyzw"])
        set_xyz(odom.twist.twist.linear, o["linear_velocity_body"])
        set_xyz(odom.twist.twist.angular, o["angular_velocity_body"])
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header = odom.header
        tf.child_frame_id = "base_link"
        set_xyz(tf.transform.translation, o["position"])
        set_quat(tf.transform.rotation, o["orientation_xyzw"])
        self.tf_broadcaster.sendTransform(tf)

        i = self.sim.imu()
        imu = Imu()
        imu.header.stamp = now
        imu.header.frame_id = "base_link"
        set_quat(imu.orientation, i["orientation_xyzw"])
        set_xyz(imu.angular_velocity, i["angular_velocity"])
        set_xyz(imu.linear_acceleration, i["linear_acceleration"])
        self.imu_pub.publish(imu)


def main():
    rclpy.init()
    node = DroneBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
