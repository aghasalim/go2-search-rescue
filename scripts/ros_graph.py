#!/usr/bin/env python3
"""Capture the ROS 2 graph for the report: nodes, topics (type, publishers, subscribers, measured rate),
a node graph like rqt_graph and the TF tree. Run it while the whole stack is up.

    python scripts/ros_graph.py results/ros_graph/robot_demo [--listen 6]

Writes nodes.txt, topics.md, graph.dot, tf.dot (and .png of both when Graphviz `dot` is installed).
Only listens: it never publishes. Rates are counted on raw messages for --listen seconds.
"""
import argparse
import os
import shutil
import subprocess
import time

HIDDEN = ("/rosout", "/parameter_events")          # hidden by rqt_graph too
HELPERS = ("transform_listener_impl", "launch_ros_", "graph_capture")   # internal nodes, not ours


def node_graph_dot(edges):
    """edges: (node, topic, 'pub' | 'sub') -> Graphviz text, nodes as ellipses and topics as boxes."""
    lines = ["digraph ros {", "  rankdir=LR;", '  node [fontname="Helvetica"];']
    for n in sorted({e[0] for e in edges}):
        lines.append(f'  "{n}" [shape=ellipse];')
    for t in sorted({e[1] for e in edges}):
        lines.append(f'  "{t}" [shape=box];')
    for n, t, kind in sorted(edges):
        lines.append(f'  "{n}" -> "{t}";' if kind == "pub" else f'  "{t}" -> "{n}";')
    return "\n".join(lines + ["}"]) + "\n"


def tf_dot(pairs):
    lines = ["digraph tf {", '  node [shape=box, fontname="Helvetica"];']
    lines += [f'  "{p}" -> "{c}" [label="{kind}"];' for (p, c), kind in sorted(pairs.items())]
    return "\n".join(lines + ["}"]) + "\n"


def render(path):
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", path, "-o", path[:-4] + ".png"], check=False)


def main():
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message
    from tf2_msgs.msg import TFMessage

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--listen", type=float, default=6.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rclpy.init()
    me = rclpy.create_node("graph_capture")
    end = time.time() + 3.0                             # discovery
    while time.time() < end:
        rclpy.spin_once(me, timeout_sec=0.1)

    nodes = sorted((ns.rstrip("/") + "/" + n) for n, ns in me.get_node_names_and_namespaces()
                   if not n.startswith(HELPERS))
    edges = set()
    for full in nodes:
        ns, n = full.rsplit("/", 1)
        ns = ns or "/"
        for t, _ in me.get_publisher_names_and_types_by_node(n, ns):
            edges.add((full, t, "pub"))
        for t, _ in me.get_subscriber_names_and_types_by_node(n, ns):
            edges.add((full, t, "sub"))
    edges = {e for e in edges if not e[1].endswith(HIDDEN)}
    topics = {t: ty[0] for t, ty in me.get_topic_names_and_types() if not t.endswith(HIDDEN)}

    counts = {t: 0 for t in topics}
    tf_pairs = {}
    static_qos = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            reliability=ReliabilityPolicy.RELIABLE)

    def on_tf(kind):
        def cb(msg):
            for tr in msg.transforms:
                tf_pairs[(tr.header.frame_id, tr.child_frame_id)] = kind
        return cb

    subs = []
    for t, ty in topics.items():
        try:
            def count(_, t=t):
                counts[t] += 1
            subs.append(me.create_subscription(get_message(ty), t, count, qos_profile_sensor_data, raw=True))
        except Exception:                              # type not installed here: no rate for it
            counts[t] = None
        if t.endswith("/tf") or t.endswith("/tf_static"):
            static = t.endswith("/tf_static")
            subs.append(me.create_subscription(TFMessage, t, on_tf("static" if static else "dynamic"),
                                               static_qos if static else qos_profile_sensor_data))
    end = time.time() + a.listen
    while time.time() < end:
        rclpy.spin_once(me, timeout_sec=0.05)

    with open(os.path.join(a.out, "nodes.txt"), "w") as f:
        f.write("\n".join(nodes) + "\n")
    with open(os.path.join(a.out, "topics.md"), "w") as f:
        f.write(f"Captured {time.strftime('%Y-%m-%d %H:%M')}, rate over {a.listen:.0f} s.\n\n")
        f.write("| Topic | Type | Publishers | Subscribers | Rate (Hz) |\n|---|---|---|---|---|\n")
        for t in sorted(topics):
            pubs = ", ".join(sorted(n for n, tt, k in edges if tt == t and k == "pub")) or "-"
            sub_ = ", ".join(sorted(n for n, tt, k in edges if tt == t and k == "sub")) or "-"
            hz = "?" if counts[t] is None else f"{counts[t] / a.listen:.1f}"
            f.write(f"| `{t}` | `{topics[t]}` | {pubs} | {sub_} | {hz} |\n")
    for name, text in (("graph.dot", node_graph_dot(edges)), ("tf.dot", tf_dot(tf_pairs))):
        path = os.path.join(a.out, name)
        with open(path, "w") as f:
            f.write(text)
        render(path)
    print(f"{len(nodes)} nodes, {len(topics)} topics, {len(tf_pairs)} TF links -> {a.out}")
    me.destroy_node()
    rclpy.try_shutdown()


def _self_check():
    g = node_graph_dot({("/a", "/t", "pub"), ("/b", "/t", "sub")})
    assert '"/a" -> "/t";' in g and '"/t" -> "/b";' in g
    assert '"map" -> "odom" [label="dynamic"];' in tf_dot({("map", "odom"): "dynamic"})


if __name__ == "__main__":
    _self_check()
    main()
