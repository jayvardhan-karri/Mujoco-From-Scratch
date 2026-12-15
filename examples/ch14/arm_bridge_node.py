# check_site: skip  (needs rclpy = ROS 2 Jazzy on Ubuntu 24.04)
# NOT EXECUTED BY THE AUTHOR: written against the ROS 2 Jazzy rclpy API.
"""Minimal MuJoCo <-> ROS 2 bridge for a fixed-base arm.

Publishes  /clock         rosgraph_msgs/msg/Clock      (simulated time)
           /joint_states  sensor_msgs/msg/JointState
Subscribes /joint_commands std_msgs/msg/Float64MultiArray -> data.ctrl

Run (Ubuntu 24.04, ROS 2 Jazzy, venv from lesson 14.2):
    source /opt/ros/jazzy/setup.bash
    source .venv/bin/activate
    python3 arm_bridge_node.py            # add --viewer for a MuJoCo window
"""
import sys
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from bridge_core import ArmSim, sim_time_to_stamp

HERE = Path(__file__).resolve().parent


def stamp(t):
    sec, nanosec = sim_time_to_stamp(t)
    return Time(sec=sec, nanosec=nanosec)


class ArmBridge(Node):
    def __init__(self, use_viewer=False):
        super().__init__("mujoco_arm_bridge")
        self.declare_parameter("rate_hz", 100.0)
        self.period = 1.0 / self.get_parameter("rate_hz").value

        self.sim = ArmSim(HERE / "two_link_arm.xml")
        self.pending_cmd = None  # latest command, applied at the next tick

        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.js_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(Float64MultiArray, "/joint_commands", self.on_command, 10)
        # This node IS the clock source: its timer must run on wall time,
        # so never start it with use_sim_time:=true.
        self.timer = self.create_timer(self.period, self.on_tick)

        self.viewer = None
        if use_viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.sim.model, self.sim.data)

        self.get_logger().info(f"joints {self.sim.joint_names}, bridge at {1 / self.period:.0f} Hz")

    def on_command(self, msg):
        if len(msg.data) != self.sim.model.nu:
            self.get_logger().warn(f"need {self.sim.model.nu} values, got {len(msg.data)}")
            return
        self.pending_cmd = list(msg.data)

    def on_tick(self):
        if self.pending_cmd is not None:
            self.sim.set_ctrl(self.pending_cmd)
            self.pending_cmd = None
        self.sim.advance(self.period)

        now = stamp(self.sim.time)
        self.clock_pub.publish(Clock(clock=now))

        js = self.sim.joint_state()
        msg = JointState()
        msg.header.stamp = now
        msg.name = js["name"]
        msg.position = js["position"]
        msg.velocity = js["velocity"]
        msg.effort = js["effort"]
        self.js_pub.publish(msg)

        if self.viewer is not None:
            if self.viewer.is_running():
                self.viewer.sync()
            else:
                raise SystemExit  # window closed -> stop the node


def main():
    rclpy.init()
    node = ArmBridge(use_viewer="--viewer" in sys.argv)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        if node.viewer is not None:
            node.viewer.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
