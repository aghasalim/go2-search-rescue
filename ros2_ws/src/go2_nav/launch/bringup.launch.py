"""Bridge + safety guard + camera TF.  ros2 launch go2_nav bringup.launch.py backend:=fake"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    backend = LaunchConfiguration("backend")
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="fake", description="fake | sdk"),
        DeclareLaunchArgument("host", default_value="192.168.12.1"),
        Node(package="go2_nav", executable="bridge", name="go2_bridge",
             parameters=[{"backend": backend, "host": LaunchConfiguration("host")}]),
        Node(package="go2_nav", executable="safety_guard", name="safety_guard"),
        # Front camera on the Go2 head. Calibrate the offset on the real dog.
        Node(package="tf2_ros", executable="static_transform_publisher", name="camera_tf",
             arguments=["--x", "0.30", "--z", "0.10",
                        "--frame-id", "base_link", "--child-frame-id", "camera"]),
    ])
