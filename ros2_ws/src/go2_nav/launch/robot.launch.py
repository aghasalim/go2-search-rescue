"""Real Go2 with the lecturers' on-robot driver (namespace /go2_01, ROS domain 42).

The driver already publishes odom, TF, scan, camera and takes cmd_vel, so no bridge:
only our safety guard sits between every command and the dog. Inputs are namespaced
too, because domain 42 is shared with other groups (a stray /cmd_vel must not move us).

  teleop / Nav2 --/go2_01/cmd_vel_in--> safety_guard --/go2_01/cmd_vel--> Go2 driver
                                            ^ /go2_01/scan, /go2_01/estop

ros2 launch go2_nav robot.launch.py                       # guard only (teleop through it)
ros2 launch go2_nav robot.launch.py slam:=true            # + mapping
ros2 launch go2_nav robot.launch.py slam:=true nav:=true  # + Nav2 (goals in Foxglove/RViz)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _include(name, cond):
    path = os.path.join(get_package_share_directory("go2_nav"), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments={"robot": "true"}.items(),
                                    condition=IfCondition(LaunchConfiguration(cond)))


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("slam", default_value="false"),
        DeclareLaunchArgument("nav", default_value="false"),
        # Scan is in go2_01/base_link (body centre, nose about 0.35 m ahead) and arrives at
        # about 4 Hz over Wi-Fi, so distances and the scan timeout are larger than for the fake dog.
        Node(package="go2_nav", executable="safety_guard", name="safety_guard",
             parameters=[{"stop_at": 0.75, "slow_at": 1.3, "scan_timeout": 1.0}],
             remappings=[("cmd_vel", "/go2_01/cmd_vel_in"),
                         ("scan", "/go2_01/scan"),
                         ("estop", "/go2_01/estop"),
                         ("cmd_vel_safe", "/go2_01/cmd_vel")]),
        _include("slam.launch.py", "slam"),
        _include("nav2.launch.py", "nav"),
    ])
