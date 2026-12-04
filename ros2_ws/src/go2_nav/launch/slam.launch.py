"""SLAM Toolbox (online async) with our Go2 settings.

ros2 launch go2_nav slam.launch.py              # fake backend frames
ros2 launch go2_nav slam.launch.py robot:=true  # real Go2 (/go2_01)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from go2_nav.params import merged_file


def _setup(context):
    cfg = os.path.join(get_package_share_directory("go2_nav"), "config")
    files = [os.path.join(cfg, "slam.yaml")]
    if LaunchConfiguration("robot").perform(context) == "true":
        files.append(os.path.join(cfg, "slam_robot.yaml"))
    slam = get_package_share_directory("slam_toolbox")
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(slam, "launch", "online_async_launch.py")),
        launch_arguments={"slam_params_file": merged_file(files, "go2_slam.yaml"),
                          "use_sim_time": "false"}.items())]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("robot", default_value="false"),
                              OpaqueFunction(function=_setup)])
