"""Nav2 with the stock nav2_bringup params plus our Go2 overrides.

Our config files only hold what differs for the Go2 (footprint, speeds, inflation,
and with robot:=true the /go2_01 frames and topics); they are deep-merged into the
nav2_params.yaml that ships with the installed Nav2.
ros2 launch go2_nav nav2.launch.py [robot:=true]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from go2_nav.params import merged_file


def _setup(context):
    nav2 = get_package_share_directory("nav2_bringup")
    cfg = os.path.join(get_package_share_directory("go2_nav"), "config")
    files = [os.path.join(nav2, "params", "nav2_params.yaml"), os.path.join(cfg, "nav2_overrides.yaml")]
    if LaunchConfiguration("robot").perform(context) == "true":
        files.append(os.path.join(cfg, "nav2_robot.yaml"))
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2, "launch", "navigation_launch.py")),
        launch_arguments={"params_file": merged_file(files, "go2_nav2_params.yaml"),
                          "use_sim_time": "false"}.items())]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("robot", default_value="false"),
                              OpaqueFunction(function=_setup)])
