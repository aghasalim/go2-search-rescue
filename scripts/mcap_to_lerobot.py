#!/usr/bin/env python3
"""Convert Go2 MCAP recordings into a LeRobot dataset for SmolVLA fine-tuning.

    python scripts/mcap_to_lerobot.py <bags_dir> <out_dir> [--task "..."] [--fps 10] [--actions-from-scan]

Every episode is resampled on one 10 Hz clock (message receive time):
  observation.images.camera1  latest front camera frame (H.264 decoded, resized to 448x252)
  observation.state         the previous action (odom on the Go2 is not usable, see README)
  action                    teleop command (vx, vy, wz) from cmd_vel, else cmd_vel_out / cmd_vel_in;
                            the last command is held for --hold s, then it counts as stop (0, 0, 0)
Bags without any command topic are skipped, unless:
  --actions-from-scan       use the motion the dog really made instead: 2-D ICP between consecutive
                            LiDAR scans gives (vx, vy, wz). Checked per episode against the IMU gyro.
  --allow-missing-actions   write zero actions, only to test the pipeline, never for real training.
Needs: pip install "lerobot[dataset]" mcap mcap-ros2-support av scipy
"""
import argparse
import bisect
import glob
import os

import av
import math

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


def icp2d(src, dst, iters=25, max_d=0.3, init=(0.0, 0.0, 0.0)):
    """Rigid 2-D transform that maps src points onto dst: (dx, dy, dtheta, inlier fraction).
    init: starting guess (e.g. from the robot's odometry), so big turns between scans still converge."""
    from scipy.spatial import cKDTree
    c, s = math.cos(init[2]), math.sin(init[2])
    tree, R, t, frac = cKDTree(dst), np.array([[c, -s], [s, c]]), np.array(init[:2], float), 0.0
    for _ in range(iters):
        p = src @ R.T + t
        d, i = tree.query(p)
        m = d < max_d
        frac = m.mean()
        if m.sum() < 20:
            break
        a, b = p[m], dst[i[m]]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0:
            Vt[1] *= -1
            dR = Vt.T @ U.T
        R, t = dR @ R, dR @ t + mb - dR @ ma
    return t[0], t[1], np.arctan2(R[1, 0], R[0, 0]), frac


def scan_points(m, near=0.3):
    """LaserScan -> (N, 2) points in the scan frame; drops the dog's own legs (< near m)."""
    r = np.asarray(m.ranges, np.float32)
    a = m.angle_min + m.angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r > max(m.range_min, near)) & (r < m.range_max)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1)


def scan_velocities(scans, min_frac=0.6):
    """Body-frame (vx, vy, wz) between consecutive scans. A bad match or an impossible speed is dropped.
    scans: (receive time, robot stamp, points). dt uses the robot stamps (no Wi-Fi jitter);
    the result is placed at the receive time, the clock the camera frames use."""
    times, vels = [], []
    for (_, s0, p0), (t1, s1, p1) in zip(scans, scans[1:]):
        dt = s1 - s0
        if not 0.05 < dt < 0.6 or len(p0) < 50 or len(p1) < 50:
            continue
        dx, dy, dth, frac = icp2d(p1, p0)      # pose at t1 seen from t0
        v = (dx / dt, dy / dt, dth / dt)
        if frac >= min_frac and np.hypot(v[0], v[1]) < 1.5 and abs(v[2]) < 3.0:
            times.append(t1)
            vels.append(tuple(float(x) for x in v))
    return times, vels


def read_bag(path, ns, need_cmd, want_scan):
    """Camera frames, commands, scans and gyro of one bag, with receive times in seconds.
    Returns None straight away if a command topic is needed but missing (no video decoding)."""
    frames, f_t, cmds, c_t, scans, gyro = [], [], {}, {}, [], []
    with open(path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        topics = {c.topic for c in r.get_summary().channels.values()}
        video = f"{ns}/camera/video/h264"
        cmd = [f"{ns}/{t}" for t in CMD_TOPICS if f"{ns}/{t}" in topics]
        if need_cmd and not cmd:
            return None
        wanted = [video] + cmd + ([f"{ns}/scan", f"{ns}/imu"] if want_scan and not cmd else [])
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
            elif ch.topic.endswith("/scan"):
                scans.append((t, m.header.stamp.sec + m.header.stamp.nanosec / 1e9, scan_points(m)))
            elif ch.topic.endswith("/imu"):
                gyro.append((t, m.angular_velocity.z))
            else:
                name = ch.topic.rsplit("/", 1)[1]
                cmds.setdefault(name, []).append((m.linear.x, m.linear.y, m.angular.z))
                c_t.setdefault(name, []).append(t)
    src = next((n for n in CMD_TOPICS if n in cmds), None)
    if src is None and scans:
        times, vels = scan_velocities(scans)
        return frames, f_t, (times, vels), "scan" if times else None, gyro
    return frames, f_t, (c_t.get(src, []), cmds.get(src, [])), src, gyro


def gyro_check(times, vels, gyro):
    """Correlation of the scan yaw rate with the IMU gyro z: near 1 means the scan actions are right."""
    if len(times) < 10 or len(gyro) < 10:
        return float("nan")
    g_t, g = zip(*gyro)
    wz = np.array([v[2] for v in vels])
    gz = np.interp(times, g_t, g)
    return float(np.corrcoef(wz, gz)[0, 1]) if wz.std() > 1e-6 and gz.std() > 1e-6 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bags")
    ap.add_argument("out")
    ap.add_argument("--repo-id", default="go2/search_rescue")
    ap.add_argument("--task", default="find the person lying on the floor and stop one meter in front of them")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--hold", type=float, default=1.0, help="seconds a command stays valid")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--actions-from-scan", action="store_true")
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
        bag = read_bag(path, a.ns, need_cmd=not (a.allow_missing_actions or a.actions_from_scan),
                       want_scan=a.actions_from_scan)
        if bag is None:
            print(f"skip {name}: no cmd_vel topic"); continue
        frames, f_t, (c_t, cmds), src, gyro = bag
        if not frames:
            print(f"skip {name}: no camera frames"); continue
        if src is None and not a.allow_missing_actions:
            print(f"skip {name}: no usable actions"); continue
        ticks = np.arange(f_t[0], f_t[-1], 1.0 / a.fps)
        imgs = hold_sample(f_t, frames, ticks, hold=1.0, default=None)
        hold = 0.5 if src == "scan" else a.hold    # scans come at ~7 Hz: a gap over 0.5 s is a lost match
        acts = hold_sample(c_t, cmds, ticks, hold, zero) if src else [zero] * len(ticks)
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
        moving = sum(max(map(abs, x)) > 0.05 for x in acts)
        check = f", wz vs IMU gyro corr {gyro_check(c_t, cmds, gyro):.2f}" if src == "scan" else ""
        print(f"{name}: {n} frames, actions from {src or 'NONE (zeros)'}, moving {moving}/{len(acts)}{check}")
    ds.finalize()
    print(f"done: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames -> {a.out}")


def _self_check():
    # resampling: hold for 1 s, then default
    assert hold_sample([0.0, 2.0], ["a", "b"], [0.5, 1.5, 2.0, 3.5], 1.0, "-") == ["a", "-", "b", "-"]
    # ICP: an L-shaped room seen from two poses; recover the known motion
    wall = np.linspace(0, 4, 200)
    room = np.concatenate([np.stack([wall, np.full_like(wall, 2.0)], 1),
                           np.stack([np.full_like(wall, 3.0), wall - 1.0], 1),
                           np.stack([wall - 2.0, np.full_like(wall, -1.5)], 1)])
    dx, dy, dth = 0.08, -0.02, 0.1                       # the dog moved this much (t0 frame)
    c, s = np.cos(dth), np.sin(dth)
    seen_t1 = (room - [dx, dy]) @ np.array([[c, -s], [s, c]])   # same room from the new pose
    ex, ey, eth, frac = icp2d(seen_t1, room)
    assert abs(ex - dx) < 0.01 and abs(ey - dy) < 0.01 and abs(eth - dth) < 0.01 and frac > 0.9, (ex, ey, eth, frac)


if __name__ == "__main__":
    _self_check()
    main()
