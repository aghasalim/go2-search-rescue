"""SLAM Toolbox (online async) with our Go2 settings.  ros2 launch go2_nav slam.launch.py"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    slam = get_package_share_directory("slam_toolbox")
    params = os.path.join(get_package_share_directory("go2_nav"), "config", "slam.yaml")
    return LaunchDescription([IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(slam, "launch", "online_async_launch.py")),
        launch_arguments={"slam_params_file": params, "use_sim_time": "false"}.items())])
