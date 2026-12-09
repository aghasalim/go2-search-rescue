"""SmolVLA driver: front camera -> fine-tuned SmolVLA -> /go2_01/cmd_vel_in (through the safety guard).

Dry run by default: it only logs the commands. Set drive:=true to publish them.

  ros2 run go2_nav vla --ros-args -p model:=/path/to/smolvla_go2_scan_v1              # log only
  ros2 run go2_nav vla --ros-args -p model:=/path/to/smolvla_go2_scan_v1 -p drive:=true

Same input as training (scripts/mcap_to_lerobot.py): H.264 frame decoded and resized to 448x252,
state = previous action, one fixed task text, 10 Hz. A new action chunk every `replan` steps.
Needs: pip install "lerobot[smolvla]" av, and ros-humble-foxglove-msgs.
"""
import time

import av
import numpy as np
import rclpy
import torch
from foxglove_msgs.msg import CompressedVideo
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

W, H = 448, 252
TASK = "find the person lying on the floor and stop one meter in front of them"


def clamp_action(a, max_v, max_w):
    """(vx, vy, wz) from the model -> limited speeds."""
    lim = (max_v, max_v, max_w)
    return tuple(float(np.clip(x, -m, m)) for x, m in zip(a, lim))


class VlaNode(Node):
    def __init__(self):
        super().__init__("vla")
        for name, default in [("model", ""), ("drive", False), ("rate", 10.0), ("replan", 5),
                              ("max_v", 0.3), ("max_w", 0.5), ("frame_timeout", 0.5), ("task", TASK),
                              ("video", "/go2_01/camera/video/h264"), ("cmd_vel", "/go2_01/cmd_vel_in")]:
            self.declare_parameter(name, default)
        g = lambda n: self.get_parameter(n).value
        self.drive, self.task, self.replan = g("drive"), g("task"), g("replan")
        self.max_v, self.max_w, self.frame_timeout = g("max_v"), g("max_w"), g("frame_timeout")

        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        t = time.monotonic()
        self.policy = SmolVLAPolicy.from_pretrained(g("model")).to(dev)
        self.policy.train(False)
        self.policy.config.n_action_steps = self.replan      # replan often instead of 50 steps open loop
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=g("model"),
            preprocessor_overrides={"device_processor": {"device": dev}})
        self.policy.reset()
        self.get_logger().info(f"model on {dev} in {time.monotonic() - t:.1f} s, "
                               f"{'DRIVING' if self.drive else 'DRY RUN (log only)'}")

        self.codec = av.CodecContext.create("h264", "r")
        self.frame, self.frame_t = None, 0.0
        self.prev = (0.0, 0.0, 0.0)
        self.n = 0
        # every H.264 packet is needed to decode the next one, so keep a queue (not KEEP_LAST 1)
        qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedVideo, g("video"), self.on_video, qos)
        self.pub = self.create_publisher(Twist, g("cmd_vel"), 10)
        self.create_timer(1.0 / g("rate"), self.tick)

    def on_video(self, m):
        try:
            for p in self.codec.parse(bytes(m.data)):
                for fr in self.codec.decode(p):
                    self.frame, self.frame_t = fr.to_ndarray(width=W, height=H, format="rgb24"), time.monotonic()
        except av.error.InvalidDataError:      # packets before the first keyframe
            pass

    def send(self, a):
        if self.drive:
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = a
            self.pub.publish(msg)

    def tick(self):
        if self.frame is None or time.monotonic() - self.frame_t > self.frame_timeout:
            if self.prev != (0.0, 0.0, 0.0):
                self.get_logger().warn("no camera frames: stop")
                self.policy.reset()
            self.prev = (0.0, 0.0, 0.0)
            self.send(self.prev)
            return
        img = torch.from_numpy(self.frame).permute(2, 0, 1).float() / 255.0
        x = self.pre({"observation.images.camera1": img,
                      "observation.state": torch.tensor(self.prev, dtype=torch.float32), "task": self.task})
        t = time.monotonic()
        with torch.inference_mode():
            act = self.post(self.policy.select_action(x)).float().cpu().numpy().reshape(-1)[:3]
        a = clamp_action(act, self.max_v, self.max_w)
        self.send(a)
        self.prev = a
        self.n += 1
        if self.n % 10 == 0:
            self.get_logger().info(f"vx {a[0]:+.2f} vy {a[1]:+.2f} wz {a[2]:+.2f}  "
                                   f"({(time.monotonic() - t) * 1000:.0f} ms)")


def main():
    rclpy.init()
    node = VlaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send((0.0, 0.0, 0.0))       # stop the dog when the node ends
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    assert clamp_action((1.0, -0.1, -2.0), 0.3, 0.5) == (0.3, -0.1, -0.5)
    print("ok")
