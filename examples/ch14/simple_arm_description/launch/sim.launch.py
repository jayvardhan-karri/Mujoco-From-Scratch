# check_site: skip  (ROS 2 launch file: needs ROS 2 Jazzy + mujoco_ros2_control)
# NOT EXECUTED BY THE AUTHOR. Modelled on mujoco_ros2_control_demos/launch/01_basic_robot.launch.py.
"""Start MuJoCo (through ros2_control), robot_state_publisher and two controllers.

    ros2 launch simple_arm_description sim.launch.py
"""
from launch import LaunchDescription
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("simple_arm_description")

    # xacro -> URDF string (the ROS 'robot_description')
    robot_description = {
        "robot_description": ParameterValue(
            Command([PathJoinSubstitution([FindExecutable(name="xacro")]), " ",
                     PathJoinSubstitution([pkg, "urdf", "simple_arm.urdf.xacro"])]),
            value_type=str,
        )
    }
    controllers = PathJoinSubstitution([pkg, "config", "controllers.yaml"])

    return LaunchDescription([
        # Publishes /robot_description and turns /joint_states into tf.
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             output="both", parameters=[robot_description, {"use_sim_time": True}]),
        # The MuJoCo-flavoured controller manager (also publishes /clock).
        Node(package="mujoco_ros2_control", executable="ros2_control_node",
             output="both", parameters=[{"use_sim_time": True}, ParameterFile(controllers)]),
        # Load + activate the controllers once the controller manager is up.
        Node(package="controller_manager", executable="spawner",
             arguments=["joint_state_broadcaster", "--param-file", controllers]),
        Node(package="controller_manager", executable="spawner",
             arguments=["arm_controller", "--param-file", controllers]),
    ])
