"""Safety guard: /cmd_vel (Nav2 or teleop) -> /cmd_vel_safe (to the bridge).

Stops on /estop (std_msgs/Bool, true = stop, false = release), on an old
command or an old scan, and cuts forward/sideways speed when something is
close in the direction of motion. Turning on the spot stays allowed.
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from go2_nav.geometry import guard, sector_min


class SafetyGuard(Node):
    def __init__(self):
        super().__init__("safety_guard")
        for name, default in [("max_v", 0.4), ("max_w", 0.8), ("stop_at", 0.55),
                              ("slow_at", 1.0), ("half_width_deg", 35.0),
                              ("cmd_timeout", 0.5), ("scan_timeout", 0.5),
                              ("rate", 20.0)]:
            self.declare_parameter(name, default)
        self.p = {n: self.get_parameter(n).value for n in
                  ("max_v", "max_w", "stop_at", "slow_at", "cmd_timeout", "scan_timeout")}
        self.half = math.radians(self.get_parameter("half_width_deg").value)

        self.cmd, self.cmd_t = Twist(), 0.0
        self.scan, self.scan_t = None, 0.0
        self.estop = False
        self.zeros_sent = 0   # stop repeating zeros once the dog has stopped
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)  # driver scan is best effort
        self.create_subscription(Bool, "estop", self.on_estop, 10)
        self.pub = self.create_publisher(Twist, "cmd_vel_safe", 10)
        self.create_timer(1.0 / self.get_parameter("rate").value, self.tick)

    def on_cmd(self, m):
        self.cmd, self.cmd_t = m, time.monotonic()

    def on_scan(self, m):
        self.scan, self.scan_t = m, time.monotonic()

    def on_estop(self, m):
        if m.data != self.estop:
            self.get_logger().warn(f"estop {'ON' if m.data else 'released'}")
        self.estop = m.data

    def tick(self):
        now = time.monotonic()
        vx, vy, wz = self.cmd.linear.x, self.cmd.linear.y, self.cmd.angular.z
        obstacle = float("inf")
        if self.scan is not None and math.hypot(vx, vy) > 1e-3:
            s = self.scan
            obstacle = sector_min(s.ranges, s.angle_min, s.angle_increment,
                                  math.atan2(vy, vx), self.half, s.range_min, s.range_max)
        out = guard(vx, vy, wz, estop=self.estop, cmd_age=now - self.cmd_t,
                    scan_age=now - self.scan_t, obstacle=obstacle, **self.p)
        if not any(out):
            # A few zeros make sure the dog stops; then stay quiet so we do not
            # fight the remote control or anyone else on the shared robot.
            if self.zeros_sent >= 5:
                return
            self.zeros_sent += 1
        else:
            self.zeros_sent = 0
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = out
        self.pub.publish(t)


def main():
    rclpy.init()
    node = SafetyGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
