#!/usr/bin/env python3
"""TF tree of a recorded bag (scripts/record_run.sh) for the report: tf.dot, tf.png, tf.md (parent, child, kind, rate).
Same drawing as scripts/ros_graph.py, for when the robot is not on the network. Needs ROS 2 (rosbag2_py), e.g. in the kit image:

    docker run --rm -v "$PWD:/repo" ros2-jazzy-go2rescue:20261204 bash -c 'source /opt/ros/jazzy/setup.bash; \
        python3 /repo/scripts/bag_tf.py /repo/runs/<bag folder> /repo/results/ros_graph/<name>'
"""
import sys, collections
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rosbag2_py
from rclpy.serialization import deserialize_message
from tf2_msgs.msg import TFMessage
from ros_graph import tf_dot, render
bag, out = sys.argv[1], sys.argv[2]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
r.set_filter(rosbag2_py.StorageFilter(topics=["/tf", "/tf_static"]))
pairs, n, t0, t1 = {}, collections.Counter(), None, None
while r.has_next():
    topic, raw, t = r.read_next()
    t0, t1 = t0 or t, t
    for tr in deserialize_message(raw, TFMessage).transforms:
        k = (tr.header.frame_id, tr.child_frame_id)
        pairs[k] = "static" if topic == "/tf_static" else "dynamic"
        n[k] += 1
dur = (t1 - t0) / 1e9
open(out + "/tf.dot", "w").write(tf_dot(pairs)); render(out + "/tf.dot")
rows = ["| Parent | Child | Kind | Rate (Hz) |", "|---|---|---|---|"]
rows += [f"| `{p}` | `{c}` | {k} | {'-' if k == 'static' else round(n[(p, c)] / dur, 1)} |" for (p, c), k in sorted(pairs.items())]
open(out + "/tf.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows)); print(f"{dur:.1f} s, {len(pairs)} transforms")
