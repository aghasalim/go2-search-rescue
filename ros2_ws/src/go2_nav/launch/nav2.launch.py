"""Nav2 with the stock nav2_bringup params plus our Go2 overrides.

Our config/nav2_overrides.yaml only holds what differs for the Go2 (footprint,
speeds, inflation); it is deep-merged into the nav2_params.yaml that ships
with the installed Nav2, so we never fall out of sync with its version.
ros2 launch go2_nav nav2.launch.py
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource


def merge(base, over):
    for k, v in over.items():
        base[k] = merge(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def _setup(context):
    nav2 = get_package_share_directory("nav2_bringup")
    ours = os.path.join(get_package_share_directory("go2_nav"), "config", "nav2_overrides.yaml")
    with open(os.path.join(nav2, "params", "nav2_params.yaml")) as f:
        params = yaml.safe_load(f)
    with open(ours) as f:
        merge(params, yaml.safe_load(f))
    out = os.path.join(tempfile.gettempdir(), "go2_nav2_params.yaml")
    with open(out, "w") as f:
        yaml.safe_dump(params, f)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2, "launch", "navigation_launch.py")),
        launch_arguments={"params_file": out, "use_sim_time": "false"}.items())]


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=_setup)])
