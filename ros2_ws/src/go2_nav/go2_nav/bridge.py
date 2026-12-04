"""Go2 <-> ROS 2 bridge.

Publishes /odom (+ TF odom->base_link), /scan, /camera/image_raw, /battery.
Sends /cmd_vel_safe to the dog. Zero velocity if no command for 0.5 s and on
shutdown, so the dog never keeps walking on a stale command.
"""
import math
import signal
import time

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import BatteryState, Image, LaserScan
from tf2_ros import TransformBroadcaster

from go2_nav.backends import FakeGo2, LecturerSdk
from go2_nav.geometry import cloud_to_scan

N_BEAMS = 360


class Bridge(Node):
    def __init__(self):
        super().__init__("go2_bridge")
        self.declare_parameter("backend", "fake")          # fake | sdk
        self.declare_parameter("host", "192.168.12.1")
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("cmd_timeout", 0.5)
        self.declare_parameter("scan_z_min", 0.05)          # calibrate on the dog
        self.declare_parameter("scan_z_max", 0.6)
        self.declare_parameter("range_min", 0.2)
        self.declare_parameter("range_max", 10.0)
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        self.robot = FakeGo2() if p("backend") == "fake" else LecturerSdk(p("host"))
        self.cmd_timeout = p("cmd_timeout")
        self.z = (p("scan_z_min"), p("scan_z_max"))
        self.rng = (p("range_min"), p("range_max"))

        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "scan", 10)
        self.img_pub = self.create_publisher(Image, "camera/image_raw", 2)
        self.bat_pub = self.create_publisher(BatteryState, "battery", 2)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel_safe", self.on_cmd, 10)
        self.last_cmd = 0.0
        self.create_timer(1.0 / p("rate"), self.tick)
        self.get_logger().info(f"backend={p('backend')}")

    def on_cmd(self, m):
        self.robot.send_velocity(m.linear.x, m.linear.y, m.angular.z)
        self.last_cmd = time.monotonic()

    def tick(self):
        if time.monotonic() - self.last_cmd > self.cmd_timeout:
            self.robot.send_velocity(0.0, 0.0, 0.0)
        s = self.robot.read()
        stamp = self.get_clock().now().to_msg()
        x, y, yaw = s["pose"]

        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf.sendTransform(t)

        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation = t.transform.rotation
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = s["vel"]
        self.odom_pub.publish(o)

        if s["points"] is not None:
            sc = LaserScan()
            sc.header.stamp, sc.header.frame_id = stamp, "base_link"
            sc.angle_min, sc.angle_increment = -math.pi, 2 * math.pi / N_BEAMS
            sc.angle_max = sc.angle_min + sc.angle_increment * (N_BEAMS - 1)
            sc.range_min, sc.range_max = self.rng
            sc.ranges = cloud_to_scan(s["points"], *self.z, N_BEAMS, *self.rng).tolist()
            self.scan_pub.publish(sc)

        if s["image"] is not None:
            im = s["image"]
            m = Image()
            m.header.stamp, m.header.frame_id = stamp, "camera"
            m.height, m.width = im.shape[:2]
            m.encoding, m.step = "bgr8", im.shape[1] * 3
            m.data = im.tobytes()
            self.img_pub.publish(m)

        if s["battery"] is not None:
            b = BatteryState()
            b.header.stamp = stamp
            b.voltage, b.percentage = s["battery"][0], s["battery"][1] / 100.0
            self.bat_pub.publish(b)

    def stop(self):
        try:
            self.robot.stop()
        except Exception as e:  # never hide the shutdown because of the SDK
            self.get_logger().error(f"stop failed: {e}")


def _interrupt(*_):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _interrupt)   # ros2 launch stop / kill -> clean stop
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        print("go2_bridge stopped: robot.stop() sent")
        node.destroy_node()
        rclpy.try_shutdown()
