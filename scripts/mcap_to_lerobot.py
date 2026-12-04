#!/usr/bin/env python3
"""Convert Go2 MCAP recordings into a LeRobot dataset for SmolVLA fine-tuning.

    python scripts/mcap_to_lerobot.py <bags_dir> <out_dir> [--task "..."] [--fps 10]

Every episode is resampled on one 10 Hz clock (message receive time):
  observation.images.camera1  latest front camera frame (H.264 decoded, resized to 448x252)
  observation.state         the previous action (odom on the Go2 is not usable, see README)
  action                    teleop command (vx, vy, wz) from cmd_vel, else cmd_vel_out / cmd_vel_in;
                            the last command is held for --hold s, then it counts as stop (0, 0, 0)
Bags without any command topic are skipped. --allow-missing-actions writes zero actions instead,
only to test the pipeline end to end, never for real training.
Needs: pip install "lerobot[dataset]" mcap mcap-ros2-support av
"""
import argparse
import bisect
import glob
import os

import av
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

W, H = 448, 252          # 16:9 like the Go2 camera; SmolVLA pads to a square itself
CAM = "observation.images.camera1"   # smolvla_base camera name, so no rename map is needed
CMD_TOPICS = ("cmd_vel", "cmd_vel_out", "cmd_vel_in")


def hold_sample(times, values, ticks, hold, default):
    """Latest value at or before each tick, if it is at most `hold` seconds old."""
    out = []
    for t in ticks:
        i = bisect.bisect_right(times, t) - 1
        out.append(values[i] if i >= 0 and t - times[i] <= hold else default)
    return out


def read_bag(path, ns, need_cmd):
    """Camera frames and commands of one bag, with receive times in seconds.
    Returns None straight away if a command topic is needed but missing (no video decoding)."""
    frames, f_t, cmds, c_t = [], [], {}, {}
    with open(path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        topics = {c.topic for c in r.get_summary().channels.values()}
        video = f"{ns}/camera/video/h264"
        wanted = [video] + [f"{ns}/{t}" for t in CMD_TOPICS if f"{ns}/{t}" in topics]
        if need_cmd and len(wanted) == 1:
            return None
        codec = av.CodecContext.create("h264", "r")
        for _, ch, msg, m in r.iter_decoded_messages(topics=wanted):
            t = msg.log_time / 1e9
            if ch.topic == video:
                try:
                    dec = [fr for p in codec.parse(bytes(m.data)) for fr in codec.decode(p)]
                except av.error.InvalidDataError:   # packets before the first keyframe
                    continue
                for fr in dec:
                    frames.append(fr.to_ndarray(width=W, height=H, format="rgb24"))
                    f_t.append(t)
            else:
                name = ch.topic.rsplit("/", 1)[1]
                cmds.setdefault(name, []).append((m.linear.x, m.linear.y, m.angular.z))
                c_t.setdefault(name, []).append(t)
    src = next((n for n in CMD_TOPICS if n in cmds), None)
    return frames, f_t, (c_t.get(src, []), cmds.get(src, [])), src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bags")
    ap.add_argument("out")
    ap.add_argument("--repo-id", default="go2/search_rescue")
    ap.add_argument("--task", default="find the person lying on the floor and stop one meter in front of them")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--hold", type=float, default=1.0, help="seconds a command stays valid")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--allow-missing-actions", action="store_true")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    vec = {"dtype": "float32", "shape": (3,), "names": ["vx", "vy", "wz"]}
    ds = LeRobotDataset.create(
        repo_id=a.repo_id, fps=a.fps, root=a.out, robot_type="unitree_go2", use_videos=True,
        features={CAM: {"dtype": "video", "shape": (H, W, 3),
                                               "names": ["height", "width", "channels"]},
                  "observation.state": vec, "action": vec})

    zero = (0.0, 0.0, 0.0)
    for path in sorted(glob.glob(os.path.join(a.bags, "**", "*.mcap"), recursive=True)):
        name = os.path.basename(os.path.dirname(path))
        bag = read_bag(path, a.ns, need_cmd=not a.allow_missing_actions)
        if bag is None:
            print(f"skip {name}: no cmd_vel topic"); continue
        frames, f_t, (c_t, cmds), src = bag
        if not frames:
            print(f"skip {name}: no camera frames"); continue
        ticks = np.arange(f_t[0], f_t[-1], 1.0 / a.fps)
        imgs = hold_sample(f_t, frames, ticks, hold=1.0, default=None)
        acts = hold_sample(c_t, cmds, ticks, a.hold, zero) if src else [zero] * len(ticks)
        prev = zero
        n = 0
        for img, act in zip(imgs, acts):
            if img is None:      # camera gap over 1 s: drop the tick
                continue
            ds.add_frame({CAM: img,
                          "observation.state": np.array(prev, np.float32),
                          "action": np.array(act, np.float32), "task": a.task})
            prev, n = act, n + 1
        ds.save_episode()
        moving = sum(max(map(abs, x)) > 1e-3 for x in acts)
        print(f"{name}: {n} frames, actions from {src or 'NONE (zeros)'}, moving {moving}/{len(acts)}")
    ds.finalize()
    print(f"done: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames -> {a.out}")


if __name__ == "__main__":
    # self-check of the resampling: hold for 1 s, then default
    assert hold_sample([0.0, 2.0], ["a", "b"], [0.5, 1.5, 2.0, 3.5], 1.0, "-") == ["a", "-", "b", "-"]
    main()
