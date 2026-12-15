"""Which Python am I, and can it see both MuJoCo and ROS 2?

Works everywhere: on Windows it simply reports that rclpy is missing.
On Ubuntu run it AFTER `source /opt/ros/jazzy/setup.bash` and activating the venv.
"""
import os
import sys

print("python      :", sys.executable)
print("version     :", sys.version.split()[0])
print("in a venv   :", sys.prefix != sys.base_prefix)
print("ROS_DISTRO  :", os.environ.get("ROS_DISTRO", "(not set - ROS not sourced)"))

try:
    import mujoco
    print("mujoco      :", mujoco.__version__, "from", os.path.dirname(mujoco.__file__))
except ImportError as e:
    print("mujoco      : MISSING ->", e)

try:
    import numpy
    print("numpy       :", numpy.__version__, "from", os.path.dirname(numpy.__file__))
except ImportError as e:
    print("numpy       : MISSING ->", e)

try:
    import rclpy
    print("rclpy       : OK from", os.path.dirname(rclpy.__file__))
except ImportError as e:
    print("rclpy       : MISSING ->", e)
