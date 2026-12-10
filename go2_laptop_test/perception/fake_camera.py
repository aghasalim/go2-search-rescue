#!/usr/bin/env python3
"""Stand-in for the Go2 camera, to test the detector without the robot.

Publishes an image file, a folder of images, a video file or a webcam as sensor_msgs/Image (bgr8, like the
go2_ros2_sdk driver) on /camera/image_raw, and optionally a JPEG copy on /camera/compressed.

  python3 fake_camera.py --source photo.jpg            # loops one picture
  python3 fake_camera.py --source D:/clips/walk.mp4     # loops a video
  python3 fake_camera.py --source 0                     # webcam 0
"""
import argparse, glob, os, time
import cv2, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CompressedImage

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--topic", default="/camera/image_raw")
ap.add_argument("--compressed-topic", default="/camera/compressed", help="'' to disable")
ap.add_argument("--fps", type=float, default=15.0)
ap.add_argument("--width", type=int, default=1280, help="resize to this width (Go2 front camera is 1280x720)")
args, ros_args = ap.parse_known_args()

def frames():
    src = args.source
    if os.path.isdir(src):
        files = sorted(f for e in ("*.jpg", "*.png", "*.jpeg") for f in glob.glob(os.path.join(src, e)))
        while True:
            for f in files:
                yield cv2.imread(f)
    elif os.path.isfile(src) and src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        img = cv2.imread(src)
        while True:
            yield img
    else:
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        while True:
            ok, f = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, f = cap.read()
                if not ok:
                    raise SystemExit(f"cannot read {src}")
            yield f

rclpy.init(args=ros_args)
node = Node("fake_go2_camera")
qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
pub = node.create_publisher(Image, args.topic, qos)
cpub = node.create_publisher(CompressedImage, args.compressed_topic, qos) if args.compressed_topic else None
node.get_logger().info(f"publishing {args.source} on {args.topic} at {args.fps} fps")
period = 1.0 / args.fps
try:
    for f in frames():
        t = time.time()
        if args.width and f.shape[1] != args.width:
            f = cv2.resize(f, (args.width, int(f.shape[0] * args.width / f.shape[1])))
        msg = Image()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "front_camera"
        msg.height, msg.width, msg.encoding = f.shape[0], f.shape[1], "bgr8"
        msg.step, msg.data = f.shape[1] * 3, np.ascontiguousarray(f).tobytes()
        pub.publish(msg)
        if cpub:
            c = CompressedImage(header=msg.header, format="jpeg",
                                data=cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
            cpub.publish(c)
        rclpy.spin_once(node, timeout_sec=0)
        time.sleep(max(0.0, period - (time.time() - t)))
except KeyboardInterrupt:
    pass
