#!/usr/bin/env python3
"""Walk through the room on its own and draw a 2-D map from the LiDAR, over the Foxglove bridge (no ROS).

Steering: every few seconds pick the most open direction in the scan (preferring straight on), turn to it,
walk. The safety rule of go2_nav/geometry.py and the robot's own obstacle avoidance stay on.
Map: consecutive scans are matched with 2-D ICP (the Go2 odometry is not usable), points drawn into a grid.
Dry run by default (maps while someone drives with the remote); --drive lets it walk by itself.

  python scripts/explore_map.py --drive --time 120          # -> map_<time>.png + .npz in the current folder
"""
import argparse
import asyncio
import math
import os
import sys
import time

import numpy as np
import websockets
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from mcap_to_lerobot import icp2d, scan_points  # noqa: E402
from vla_foxglove import ZERO, Robot, guard, sector_min  # noqa: E402


def open_heading(s, prefer=0.25, half=math.radians(20), cap=3.0):
    """(heading rad, free distance m) of the most open direction; small penalty for turning away from straight."""
    best = (0.0, -1.0, -1e9)
    for deg in range(-180, 180, 10):
        h = math.radians(deg)
        free = min(cap, sector_min(s.ranges, s.angle_min, s.angle_increment, h, half, s.range_min, s.range_max))
        score = free - prefer * abs(h)
        if score > best[2]:
            best = (h, free, score)
    return best[0], best[1]


def draw_map(points, path, out, res=0.05):
    pts = np.concatenate(points) if points else np.zeros((1, 2))
    lo = np.minimum(pts.min(0), np.array(path).min(0)) - 0.5
    hi = np.maximum(pts.max(0), np.array(path).max(0)) + 0.5
    w, h = ((hi - lo) / res).astype(int) + 1
    img = Image.new("RGB", (w, h), "white")
    px = img.load()
    for x, y in ((pts - lo) / res).astype(int):
        px[x, h - 1 - y] = (0, 0, 0)
    d = ImageDraw.Draw(img)
    xy = [((p[0] - lo[0]) / res, h - 1 - (p[1] - lo[1]) / res) for p in path]
    if len(xy) > 1:
        d.line(xy, fill=(220, 0, 0), width=2)
    d.ellipse([xy[0][0] - 4, xy[0][1] - 4, xy[0][0] + 4, xy[0][1] + 4], fill=(0, 160, 0))   # start
    img.save(out)
    np.savez(out.replace(".png", ".npz"), points=pts, path=np.array(path))
    print(f"map {w * res:.1f} x {h * res:.1f} m, {len(pts)} points -> {out}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="10.32.1.59")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--drive", action="store_true", help="walk by itself (default: only map)")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--speed", type=float, default=0.4)
    ap.add_argument("--max-w", type=float, default=0.5)
    ap.add_argument("--stop-at", type=float, default=0.75)
    ap.add_argument("--slow-at", type=float, default=1.3)
    a = ap.parse_args()

    async with websockets.connect(f"ws://{a.robot}:8765", max_size=None,
                                  subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"]) as ws:
        bot = Robot(ws, a.ns)
        await bot.setup(a.drive)
        rx = asyncio.create_task(bot.receive())
        pose, path, points = np.zeros(3), [(0.0, 0.0)], []
        prev_pts, prev_scan, goal, goal_t, zeros, n = None, None, None, 0.0, 0, 0
        t_end = time.monotonic() + a.time
        print("DRIVING" if a.drive else "MAP ONLY (drive it with the remote)")
        try:
            while time.monotonic() < t_end:
                t0 = time.monotonic()
                s = bot.scan
                if s is not None and s is not prev_scan:          # new scan: match it to the last one
                    prev_scan, p = s, scan_points(s)
                    if prev_pts is not None and len(p) > 50 and len(prev_pts) > 50:
                        dx, dy, dth, frac = icp2d(p, prev_pts)
                        if frac > 0.6 and math.hypot(dx, dy) < 0.5:
                            c, si = math.cos(pose[2]), math.sin(pose[2])
                            pose += (c * dx - si * dy, si * dx + c * dy, dth)
                            path.append((pose[0], pose[1]))
                    if len(p) > 50:
                        prev_pts = p
                        c, si = math.cos(pose[2]), math.sin(pose[2])
                        points.append(p[::3] @ np.array([[c, si], [-si, c]]) + pose[:2])
                act = ZERO
                if s is not None:
                    if goal is None or t0 - goal_t > 3.0:            # re-pick the open direction every 3 s
                        goal, free = open_heading(s)
                        goal_t, goal_yaw = t0, pose[2] + goal
                    err = (goal_yaw - pose[2] + math.pi) % (2 * math.pi) - math.pi
                    walk = abs(err) < 0.3 and free > a.slow_at
                    act = (a.speed if walk else 0.0, 0.0, float(np.clip(1.5 * err, -a.max_w, a.max_w)))
                out = guard(*act, estop=False, cmd_age=0.0, scan_age=t0 - bot.scan_t,
                            obstacle=bot.obstacle(act[0], act[1]), max_v=a.speed, max_w=a.max_w,
                            stop_at=a.stop_at, slow_at=a.slow_at, scan_timeout=1.0)
                if a.drive and (any(out) or zeros < 5):
                    await bot.send(out)
                zeros = 0 if any(out) else zeros + 1
                n += 1
                if n % 10 == 0:
                    print(f"pose x {pose[0]:+.2f} y {pose[1]:+.2f} yaw {math.degrees(pose[2]):+.0f}  "
                          f"sent {out[0]:+.2f} {out[2]:+.2f}")
                await asyncio.sleep(max(0.0, 0.1 - (time.monotonic() - t0)))
        finally:
            if a.drive:
                for _ in range(3):
                    await bot.send(ZERO)
            rx.cancel()
            draw_map(points, path, f"map_{time.strftime('%H%M%S')}.png")


if __name__ == "__main__":
    from types import SimpleNamespace
    r = [1.0] * 360
    r[240:300] = [5.0] * 60                     # open only around +90 deg (index 270 of -180..180)
    fake = SimpleNamespace(ranges=r, angle_min=-math.pi, angle_increment=math.radians(1), range_min=0.1, range_max=10)
    assert abs(math.degrees(open_heading(fake)[0]) - 90) <= 10
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("stopped")
