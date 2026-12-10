#!/usr/bin/env python3
"""Walk through the room on its own and draw a 2-D map from the LiDAR, over the Foxglove bridge (no ROS).

Steering: walk straight while that leads through free floor the dog has not walked near yet (Coverage grid); when
nothing new is straight ahead, follow the shortest route over the seen floor to the nearest unvisited spot. When no
unvisited floor can be reached, the room is covered and it stops. --open-only gives the old "most open direction"
rule. The safety rule of go2_nav/geometry.py and the robot's own obstacle avoidance stay on.
Tested closed loop in scripts/sim_explore.py (three simulated rooms, with pose drift).
Map: consecutive scans are matched with 2-D ICP (the Go2 odometry is not usable), points drawn into a grid.
Dry run by default (maps while someone drives with the remote); --drive lets it walk by itself.

  python scripts/explore_map.py --drive                     # -> map_<time>.png + .npz in the current folder
  python scripts/explore_map.py --drive --record runs/      # also saves camera + map image + command (VLA data)
  python scripts/explore_map.py --drive --find models/smoke_y11/smoke_y11.pt --conf 0.25   # search and rescue (Pawel's pose model;
  #   on run_1210_144012 it saw the lying person 9 s sooner than yolo11n + --posture posture_go2prop.pt, at 11 vs 23 ms)
"""
import argparse
import asyncio
import collections
import json
import math
import os
import sys
import time

import numpy as np
import websockets
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from mcap_to_lerobot import icp2d, scan_points  # noqa: E402
from vla_foxglove import H, W, ZERO, Robot, above_floor, approach_cmd, guard, is_lying, sector_min  # noqa: E402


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


WALK_FREE = 1.0    # m free ahead needed to start walking; must stay below coverage_heading's min_free
ROUTE_FREE = 0.85  # m free on a planned route is enough to walk (the guard stops at 0.75 m)
GUARD_HALF = math.radians(35)   # half-width of the safety guard's look-ahead (Robot.obstacle); pick with the same


def view_cone(blocked, ij, yaw, cells, fov=math.radians(45)):
    """Grid cells the camera sees from cell ij facing yaw: rays within +-fov out to `cells`, each stopping at the
    first blocked cell. (N, 2) int array."""
    a = yaw + np.linspace(-fov, fov, int(2 * fov / math.radians(2)) + 1)
    d = np.arange(0.5, cells, 0.5)
    pts = (np.asarray(ij, float)[None, None, :] + 0.5 + d[None, :, None] * np.stack([np.cos(a), np.sin(a)], 1)[:, None, :])
    ii = np.clip(pts.astype(int), 0, np.array(blocked.shape) - 1)
    hit = blocked[ii[..., 0], ii[..., 1]]
    keep = np.cumsum(hit, axis=1) == 0                     # up to (not including) the first wall on each ray
    return ii[keep]


class Coverage:
    """World grid: free floor seen by the LiDAR, walls, and floor the dog has walked near (within `reach` m).
    look > 0 (search mode): floor the camera has looked at (view_cone, up to `look` m) also counts as visited,
    so the dog routes to floor it has not seen yet instead of walking past every spot."""

    def __init__(self, size=40.0, res=0.1, reach=0.7, look=0.0):
        self.res, self.n, self.reach, self.look = res, int(size / res), reach, look
        self.free, self.wall, self.visited, self.walked = (np.zeros((self.n, self.n), bool) for _ in range(4))
        self.route_from = None              # pose of the last route pick, to notice when a route goes nowhere

    def cell(self, xy):
        return np.clip(np.floor(np.asarray(xy) / self.res).astype(int) + self.n // 2, 0, self.n - 1)

    def add_scan(self, pose, pts):
        """pts: (N, 2) scan points in the robot frame. Cells along each beam are free, its end is a wall."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        w = pts @ np.array([[c, s], [-s, c]]) + pose[:2]
        t = np.linspace(0.0, 0.97, 40)[:, None, None]       # stop short of the hit, so its own wall stays
        ij = self.cell((pose[:2] + t * (w - pose[:2])).reshape(-1, 2))
        self.free[ij[:, 0], ij[:, 1]] = True
        self.wall[ij[:, 0], ij[:, 1]] = False       # a beam went through: an old wall here was pose drift
        ij = self.cell(w)
        self.wall[ij[:, 0], ij[:, 1]] = True

    def visit(self, pose):
        r = int(self.reach / self.res)
        i, j = self.cell(pose[:2])
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disk = xx ** 2 + yy ** 2 <= r * r
        i0, j0 = max(0, i - r), max(0, j - r)
        sub = self.visited[i0:i + r + 1, j0:j + r + 1]
        sub |= disk[i0 - (i - r):i0 - (i - r) + sub.shape[0], j0 - (j - r):j0 - (j - r) + sub.shape[1]]
        self.walked[i0:i + r + 1, j0:j + r + 1] |= disk[i0 - (i - r):i0 - (i - r) + sub.shape[0],
                                                        j0 - (j - r):j0 - (j - r) + sub.shape[1]]
        if self.look > 0:
            c = view_cone(self.wall | ~self.free, (i, j), pose[2], self.look / self.res)   # not into unmapped floor
            self.visited[c[:, 0], c[:, 1]] = True

    def new_floor(self, pose, heading, dist, width=0.8):
        """Free, not yet visited cells in a `width` m lane from the robot along `heading` (robot frame) for `dist` m."""
        yaw = pose[2] + heading
        d = np.arange(0.3, dist, self.res / 2)[:, None, None]
        lat = np.arange(-width / 2, width / 2 + 1e-6, self.res / 2)[None, :, None]
        fwd, side = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        ij = np.unique(self.cell((pose[:2] + d * fwd + lat * side).reshape(-1, 2)), axis=0)
        m = self.free[ij[:, 0], ij[:, 1]] & ~self.visited[ij[:, 0], ij[:, 1]] & ~self.wall[ij[:, 0], ij[:, 1]]
        return int(m.sum())

    def route(self, pose, clearance=0.5, goal_clearance=0.5, lookahead=1.0, min_left=20):
        """Shortest route over seen floor (kept `clearance` m from walls) to the nearest floor not yet walked near.
        0.5 m clearance keeps the route out of the safety guard's cone (stops at 0.75 m within +-35 deg); targets
        keep 0.8 m, so the guard never stops the dog before it gets there (floor nearer walls counts by `reach`).
        Returns (heading in the robot frame toward the point `lookahead` m along the route, cells left to visit,
        target x y), or (None, cells left, None) when no unvisited floor can be reached: the room is covered."""
        from scipy.ndimage import binary_dilation
        ii, jj = np.nonzero(self.free)
        if len(ii) == 0:
            return None, 0, None
        i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1          # work only on the seen area
        ok = self.free[i0:i1, j0:j1] & ~binary_dilation(self.wall[i0:i1, j0:j1], iterations=int(clearance / self.res))
        wall = self.wall[i0:i1, j0:j1]
        goal = (self.free[i0:i1, j0:j1] & ~binary_dilation(wall, iterations=int(goal_clearance / self.res))
                & ~self.visited[i0:i1, j0:j1])
        if self.look > 0 and goal.sum() < min_left:    # everything looked at: walk near the rest, as without look
            goal = (self.free[i0:i1, j0:j1] & ~binary_dilation(wall, iterations=int(goal_clearance / self.res))
                    & ~self.walked[i0:i1, j0:j1])
        left = int(goal.sum())
        if left < min_left:
            return None, left, None
        si, sj = self.cell(pose[:2]) - (i0, j0)
        r = int((clearance + 0.2) / self.res)                  # the dog may stand closer to a wall than the route
        near = np.zeros_like(ok)
        near[max(0, si - r):si + r + 1, max(0, sj - r):sj + r + 1] = True
        ok |= near & self.free[i0:i1, j0:j1] & ~self.wall[i0:i1, j0:j1]
        prev = -np.ones(ok.shape, np.int64)
        start = int(np.ravel_multi_index((np.clip(si, 0, ok.shape[0] - 1), np.clip(sj, 0, ok.shape[1] - 1)), ok.shape))
        prev.flat[start] = start
        q, end = collections.deque([start]), None
        while q:
            c = q.popleft()
            ci, cj = divmod(c, ok.shape[1])
            if goal[ci, cj]:
                end = c
                break
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = ci + di, cj + dj
                if 0 <= ni < ok.shape[0] and 0 <= nj < ok.shape[1] and ok[ni, nj] and prev[ni, nj] < 0:
                    prev[ni, nj] = c
                    q.append(ni * ok.shape[1] + nj)
        if end is None:
            return None, left, None
        path = [end]
        while path[-1] != start:
            path.append(int(prev.flat[path[-1]]))
        path = path[::-1]
        to_xy = lambda c: (np.array(divmod(c, ok.shape[1])) + (i0, j0) - self.n // 2 + 0.5) * self.res
        wx, wy = to_xy(path[min(len(path) - 1, int(lookahead / self.res))])
        h = math.atan2(wy - pose[1], wx - pose[0]) - pose[2]
        return (h + math.pi) % (2 * math.pi) - math.pi, left, to_xy(end)

    def ego(self, pose, size=128, res=0.1):
        """size x size RGB image of the grid around the dog, dog in the centre facing up:
        red = wall, green = seen free floor, blue = floor walked near. The VLA's map input."""
        k = (np.arange(size) - size / 2 + 0.5) * res
        fwd, left = np.meshgrid(k[::-1], -k, indexing="ij")         # image row 0 = ahead, column 0 = left
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xy = np.stack([pose[0] + c * fwd - s * left, pose[1] + s * fwd + c * left], -1)
        ij = self.cell(xy.reshape(-1, 2))
        img = np.zeros((size * size, 3), np.uint8)
        img[:, 0] = self.wall[ij[:, 0], ij[:, 1]] * 255
        img[:, 1] = self.free[ij[:, 0], ij[:, 1]] * 255
        img[:, 2] = self.visited[ij[:, 0], ij[:, 1]] * 255
        return img.reshape(size, size, 3)

    def fraction(self):
        """Share of the free floor seen so far that the dog has walked near."""
        floor = self.free & ~self.wall
        return float((floor & self.visited).sum()) / max(1, int(floor.sum()))


class PersonSearch:
    """Search and rescue: the detector (yolo11n + posture classifier, or a pose model like smoke_y11 alone) runs on every camera frame while the dog explores. A lying person seen in
    `confirm` frames in a row takes over the steering (turn to them, walk, slow down near them) until their box
    covers `stop_area` of the image (about 1 m away), then the dog stops: found. Lost for `lost_after` s: explore on."""

    def __init__(self, yolo_pt=None, posture_pt=None, conf=0.3, stop_area=0.4, speed=0.3, confirm=3, lost_after=4.0):
        self.conf, self.stop_area, self.speed, self.confirm, self.lost_after = conf, stop_area, speed, confirm, lost_after
        self.seen, self.close, self.active, self.found, self.last_t, self.boxes = 0, 0, False, False, -1e9, []
        if yolo_pt:
            import torch
            from ultralytics import YOLO
            self.yolo, self.clf = YOLO(yolo_pt), (YOLO(posture_pt) if posture_pt else None)
            self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
            self.pose = None
            if self.yolo.task == "pose" and not posture_pt:     # Pawel's smoke_y11: posture from the 17 keypoints
                sys.path.insert(0, os.path.dirname(os.path.abspath(yolo_pt)))
                from yolo_posture import classify_posture  # noqa: E402  (next to the .pt, with posture_clf.npz)
                self.pose = classify_posture

    def _lying(self, px, kp, shape, min_p=0.8):
        """smoke_y11 posture says lying with p >= min_p. On run_1210_144012 the real lying person scored >= 0.99;
        an office chair with a backpack scored 0.5-0.7 when close (run_1210_150516: the dog stopped at it)."""
        name, p = self.pose(px, kp, shape, return_probs=True)
        return name == "lying" and p is not None and p[0] >= min_p

    def lying_people(self, frame):
        """Normalised boxes (x1, y1, x2, y2) of people the posture classifier calls lying
        (without a classifier: wider than tall in pixels)."""
        r = self.yolo(frame[:, :, ::-1], classes=[0], conf=self.conf, verbose=False, device=self.dev)[0]
        boxes = [tuple(b) for b in r.boxes.xyxyn.tolist()]
        if self.pose:
            return [b for b, px, kp in zip(boxes, r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy())
                    if not above_floor(b) and self._lying(px, kp, r.orig_shape)]
        if self.clf:
            return [b for b in boxes if is_lying(self.clf, frame, b)]
        return [b for b in boxes if (b[2] - b[0]) * W > (b[3] - b[1]) * H]

    def step(self, boxes, t):
        """Command that replaces the explorer's, or None to keep exploring."""
        if self.found:
            return ZERO
        self.boxes, self.seen = boxes, (self.seen + 1 if boxes else 0)
        if boxes:
            self.last_t = t
        if self.seen >= self.confirm:
            self.active = True
        if self.active and t - self.last_t > self.lost_after:
            self.active = self.close = False
        if not self.active:
            return None
        if not boxes:
            return ZERO                       # a missed frame or two: wait for them to show again
        act, area = approach_cmd(boxes, self.stop_area, v=self.speed)
        self.close = self.close + 1 if area >= self.stop_area else 0
        if self.close >= 3:                   # close in 3 frames in a row, not one flicker
            self.found = True
            return ZERO
        return act


def coverage_heading(s, pose, cov, min_free=WALK_FREE + 0.2, cap=4.0, turn_cost=15.0, half=GUARD_HALF):
    """(heading, free m, new cells) of the open direction with the most unvisited floor; turning costs a little."""
    best = (None, 0.0, 0, -1e9)
    for deg in range(-180, 180, 15):
        h = math.radians(deg)
        free = min(cap, sector_min(s.ranges, s.angle_min, s.angle_increment, h, half, s.range_min, s.range_max))
        if free < min_free:
            continue
        new = cov.new_floor(pose, h, free)
        score = new - turn_cost * abs(h)
        if score > best[3]:
            best = (h, free, new, score)
    return best[:3]


def clear_heading(s, h, need=0.9, max_off=90):
    """The direction nearest to h (robot frame) the safety guard lets the dog walk (nothing within `need` m in its
    +-35 deg cone), so a route that cuts past a corner does not stall at the guard; h itself if none is."""
    for off in sorted(range(-max_off, max_off + 1, 10), key=abs):
        c = h + math.radians(off)
        if sector_min(s.ranges, s.angle_min, s.angle_increment, c, GUARD_HALF, s.range_min, s.range_max) > need:
            return (c + math.pi) % (2 * math.pi) - math.pi
    return h


def pick_goal(s, pose, cov, nothing_new, open_only=False, done_cells=30, walked=True):
    """Next goal: (heading in robot frame, free m, nothing_new count, covered?).
    1. a straight, open direction with new floor; 2. else the route to the nearest unvisited floor;
    3. no unvisited floor reachable twice in a row: covered."""
    if open_only:
        goal, free = open_heading(s)
        return goal, free, 0, False
    goal, free, new = coverage_heading(s, pose, cov)
    if goal is not None and new > done_cells:
        cov.route_from = None
        return goal, free, 0, False
    goal, left, target = cov.route(pose)
    if goal is not None and walked and cov.route_from is not None and np.hypot(*(pose[:2] - cov.route_from)) < 0.15:
        cov.visit(np.r_[cov.route_target, 0.0])       # faced the route and still did not move: give that spot up
        goal, left, target = cov.route(pose)
    cov.route_from = None if goal is None else pose[:2].copy()
    cov.route_target = target
    if goal is None:
        nothing_new += 1
        if nothing_new >= 2:
            return None, 0.0, nothing_new, True
        goal, free = open_heading(s, half=GUARD_HALF)
        return goal, free, nothing_new, False
    goal = clear_heading(s, goal)
    # the route keeps clear of walls, so judge the way ahead on a narrow beam; the guard still slows and stops
    free = min(4.0, sector_min(s.ranges, s.angle_min, s.angle_increment, goal, math.radians(10),
                               s.range_min, s.range_max))
    return goal, (WALK_FREE + 0.01 if free > ROUTE_FREE else free), 0, False


class GoalClock:
    """When to pick the next goal: `walk_for` s after the dog first faces it (turning time does not count: the real
    Go2 turns at 0.2 rad/s when asked 0.5), or `give_up` s after the pick if it never manages to face it.
    walked: the last goal was faced, so not moving since then means the way there is blocked."""

    def __init__(self, walk_for=3.0, give_up=25.0):
        self.walk_for, self.give_up, self.t, self.faced = walk_for, give_up, -1e9, None

    def start(self, t):
        self.t, self.faced = t, None

    @property
    def walked(self):
        return self.faced is not None

    def due(self, pose, goal_yaw, t):
        if self.faced is None and abs((goal_yaw - pose[2] + math.pi) % (2 * math.pi) - math.pi) < 0.3:
            self.faced = t
        return (self.faced is not None and t - self.faced > self.walk_for) or t - self.t > self.give_up


def steer(pose, goal_yaw, free, speed, max_w):
    """Turn toward goal_yaw; walk only when roughly facing it and the way is open (the guard slows and stops it)."""
    err = (goal_yaw - pose[2] + math.pi) % (2 * math.pi) - math.pi
    walk = abs(err) < 0.3 and free > WALK_FREE
    return (speed if walk else 0.0, 0.0, float(np.clip(1.5 * err, -max_w, max_w)))


EXPLORE_TASK = "explore the whole room so every part of the floor is seen"


class VlaExplorer:
    """SmolVLA that drives from the map image (Coverage.ego in the camera1 slot) and the previous command.
    Trained on the coverage explorer's own commands (scripts/sim_explore.py --make-data)."""

    def __init__(self, path, replan=10, steps=10):
        from vla_foxglove import load
        self.policy, self.pre, self.post, _ = load(path, replan, steps)
        cfg = os.path.join(path, "distill_config.json")
        self.zero_state = os.path.exists(cfg) and json.load(open(cfg)).get("zero_state", False)

    def __call__(self, ego, prev):
        import torch
        x = self.pre({"observation.images.camera1": torch.from_numpy(ego).permute(2, 0, 1).float() / 255.0,
                      "observation.state": torch.tensor((0.0, 0.0, 0.0) if self.zero_state else prev, dtype=torch.float32),
                      "task": EXPLORE_TASK})
        with torch.inference_mode():
            a = self.post(self.policy.select_action(x))
        return tuple(float(v) for v in a.float().cpu().numpy().reshape(-1)[:3])


def odom_delta(a, b):
    """Move from odometry pose a to b (x, y, yaw) in a's own frame, or None if either is missing."""
    if a is None or b is None:
        return None
    c, s = math.cos(a[2]), math.sin(a[2])
    d = b[:2] - a[:2]
    return (c * d[0] + s * d[1], -s * d[0] + c * d[1], (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi)


def scan_step(p, prev_pts, guess, max_fix=0.15, max_turn_fix=math.radians(8)):
    """Robot move between two scans. Scan matching starts from the odometry guess; if it lands far from
    the guess (bad match), trust the odometry: its yaw comes from the IMU and does not lose turns like
    LiDAR-only matching did. Without odometry: scan matching alone, as before. None = skip this scan."""
    dx, dy, dth, frac = icp2d(p, prev_pts, init=guess or (0.0, 0.0, 0.0))
    if guess is None:
        return (dx, dy, dth) if frac > 0.6 and math.hypot(dx, dy) < 0.5 else None
    off = abs((dth - guess[2] + math.pi) % (2 * math.pi) - math.pi)
    if frac > 0.6 and math.hypot(dx - guess[0], dy - guess[1]) < max_fix and off < max_turn_fix:
        return dx, dy, dth
    return guess


def draw_map(points, path, out, res=0.05, cov=None):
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
    grid = {}
    if cov is not None and cov.free.any():    # free/wall grid seen while walking: sim_explore.py can drive in it
        ii, jj = np.nonzero(cov.free | cov.wall)
        i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
        grid = dict(free=cov.free[i0:i1, j0:j1], wall=cov.wall[i0:i1, j0:j1], grid_res=cov.res,
                    grid_origin=(np.array([i0, j0]) - cov.n // 2) * cov.res)
    np.savez(out.replace(".png", ".npz"), points=pts, path=np.array(path), **grid)
    print(f"map {w * res:.1f} x {h * res:.1f} m, {len(pts)} points -> {out}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="10.32.1.59")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--drive", action="store_true", help="walk by itself (default: only map)")
    ap.add_argument("--time", type=float, default=300.0, help="hard stop (s); it stops earlier once the room is covered")
    ap.add_argument("--speed", type=float, default=0.4)
    ap.add_argument("--max-w", type=float, default=0.5)
    ap.add_argument("--stop-at", type=float, default=0.75)
    ap.add_argument("--slow-at", type=float, default=1.3)
    ap.add_argument("--open-only", action="store_true", help="old rule: most open direction, no coverage map")
    ap.add_argument("--done-cells", type=int, default=30, help="covered when no direction has more new cells than this")
    ap.add_argument("--policy", metavar="MODEL", help="let this SmolVLA drive from the map image instead of the rule")
    ap.add_argument("--record", metavar="DIR", help="save camera, map image, pose and command at 10 Hz for VLA training")
    ap.add_argument("--turn-sign", type=float, default=1.0,
                    help="+1: +wz turns left (ROS; go2_01 measured 10 Dec with /odom and LiDAR); -1 for a dog wired the other way")
    ap.add_argument("--find", metavar="YOLO_PT", help="search and rescue: explore until a lying person is seen, then go to them")
    ap.add_argument("--posture", metavar="CLS_PT", help="find: lying/sitting/standing classifier (default: wider than tall)")
    ap.add_argument("--conf", type=float, default=0.3, help="find: detector confidence threshold")
    ap.add_argument("--look", type=float, default=1.5, help="find: floor the camera saw up to this far counts as searched"
                    " (sim, 40 hidden people x 7 rooms: 91%% seen, 90%% of them by 132 s; walking near all: 89%%, 216 s)")
    ap.add_argument("--stop-area", type=float, default=0.4, help="find: stop when the person's box covers this much of the image")
    ap.add_argument("--look-first", type=float, default=16.0, help="find: turn on the spot this long (s) before exploring")
    a = ap.parse_args()
    if a.record and not a.drive:
        ap.error("--record needs --drive: without it the saved commands are not what the dog did")

    async with websockets.connect(f"ws://{a.robot}:8765", max_size=None,
                                  subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"]) as ws:
        bot = Robot(ws, a.ns, a.turn_sign)
        await bot.setup(a.drive)
        rx = asyncio.create_task(bot.receive())
        pose, path, points = np.zeros(3), [(0.0, 0.0)], []
        prev_pts, prev_scan, prev_odom, goal, goal_t, zeros, n = None, None, None, None, 0.0, 0, 0
        cov, nothing_new, prev, clock = Coverage(look=a.look if a.find else 0.0), 0, ZERO, GoalClock()
        vla = VlaExplorer(a.policy) if a.policy else None
        finder = PersonSearch(a.find, a.posture, a.conf, a.stop_area, min(a.speed, 0.3)) if a.find else None
        t_start, log, look_yaw, turned = time.monotonic(), None, None, 0.0
        if a.record:
            run_dir = os.path.join(a.record, time.strftime("run_%m%d_%H%M%S"))
            os.makedirs(os.path.join(run_dir, "camera"))
            os.makedirs(os.path.join(run_dir, "map"))
            log = open(os.path.join(run_dir, "steps.csv"), "w")
            log.write("step,time,x,y,yaw,ax,ay,az,vx,vy,wz,covered\n")      # a* = command, v* = after the guard
            print(f"recording to {run_dir}")
        t_end = time.monotonic() + a.time
        print("DRIVING" if a.drive else "MAP ONLY (drive it with the remote)")
        try:
            while time.monotonic() < t_end:
                t0 = time.monotonic()
                s = bot.scan
                if s is not None and s is not prev_scan:          # new scan: match it to the last one
                    prev_scan, p, od = s, scan_points(s), bot.odom
                    if prev_pts is not None and len(p) > 50 and len(prev_pts) > 50:
                        step = scan_step(p, prev_pts, odom_delta(prev_odom, od))
                        if step is not None:
                            dx, dy, dth = step
                            c, si = math.cos(pose[2]), math.sin(pose[2])
                            pose += (c * dx - si * dy, si * dx + c * dy, dth)
                            path.append((pose[0], pose[1]))
                    prev_odom = od
                    if len(p) > 50:
                        prev_pts = p
                        c, si = math.cos(pose[2]), math.sin(pose[2])
                        points.append(p[::3] @ np.array([[c, si], [-si, c]]) + pose[:2])
                        cov.add_scan(pose, p[::2])
                    cov.visit(pose)
                act = ZERO
                if s is not None and vla:
                    if t0 - goal_t > 3.0:                             # the map says when the room is done
                        goal_t = t0
                        nothing_new = nothing_new + 1 if cov.route(pose)[0] is None else 0
                        if nothing_new >= 2:
                            print(f"ROOM COVERED: {cov.fraction():.0%} of the free floor walked near")
                            break
                    act = await asyncio.to_thread(vla, cov.ego(pose), prev)
                elif s is not None:
                    if goal is None or clock.due(pose, goal_yaw, t0):
                        goal, free, nothing_new, covered = pick_goal(s, pose, cov, nothing_new, a.open_only, a.done_cells,
                                                                     clock.walked)
                        if covered:
                            print(f"ROOM COVERED: {cov.fraction():.0%} of the free floor walked near")
                            break
                        clock.start(t0)
                        goal_yaw = pose[2] + goal
                    act = steer(pose, goal_yaw, free, a.speed, a.max_w)
                if finder and s is not None:
                    if t0 - t_start < a.look_first:
                        act = (0.0, 0.0, 0.5)                       # look all around before walking anywhere
                        if bot.odom is not None:
                            if look_yaw is not None:                # add up the turn step by step (no wrap at 180)
                                turned += (bot.odom[2] - look_yaw + math.pi) % (2 * math.pi) - math.pi
                            look_yaw = bot.odom[2]
                            if t0 - t_start > 6.0 and turned < -math.radians(20):   # told left, went right
                                print("STOP: the dog turns the opposite way to the command (odometry). "
                                      "Is another program driving it? Try --turn-sign -1 only if this repeats alone.")
                                break
                    if bot.frame is not None and t0 - bot.frame_t < 0.5:
                        frame = bot.frame
                        take = finder.step(await asyncio.to_thread(finder.lying_people, frame), t0)
                        if take is not None:
                            act = take
                        if finder.found:
                            img = Image.fromarray(frame)
                            d = ImageDraw.Draw(img)
                            for b in finder.boxes:
                                d.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=(255, 0, 0), width=3)
                            img.save(f"found_{time.strftime('%H%M%S')}.jpg")
                            print(f"FOUND A LYING PERSON at map x {pose[0]:+.2f} y {pose[1]:+.2f}, stopped; "
                                  f"covered {cov.fraction():.0%}")
                            break
                out = guard(*act, estop=False, cmd_age=0.0, scan_age=t0 - bot.scan_t,
                            obstacle=bot.obstacle(act[0], act[1]), max_v=a.speed, max_w=a.max_w,
                            stop_at=a.stop_at, slow_at=a.slow_at, scan_timeout=1.0)
                if a.drive and (any(out) or zeros < 5):
                    await bot.send(out)
                zeros = 0 if any(out) else zeros + 1
                if log and s is not None and bot.frame is not None and t0 - bot.frame_t < 0.5:
                    Image.fromarray(bot.frame).resize((W, H)).save(os.path.join(run_dir, "camera", f"{n:06d}.jpg"), quality=90)
                    Image.fromarray(cov.ego(pose)).save(os.path.join(run_dir, "map", f"{n:06d}.png"))
                    log.write(f"{n},{t0:.3f},{pose[0]:.3f},{pose[1]:.3f},{pose[2]:.4f},{act[0]:.3f},{act[1]:.3f},"
                              f"{act[2]:.3f},{out[0]:.3f},{out[1]:.3f},{out[2]:.3f},{cov.fraction():.3f}\n")
                prev = act
                n += 1
                if n % 10 == 0:
                    print(f"pose x {pose[0]:+.2f} y {pose[1]:+.2f} yaw {math.degrees(pose[2]):+.0f}  "
                          f"covered {cov.fraction():.0%}  sent {out[0]:+.2f} {out[2]:+.2f}")
                await asyncio.sleep(max(0.0, 0.1 - (time.monotonic() - t0)))
        finally:
            if a.drive:
                for _ in range(3):
                    await bot.send(ZERO)
            rx.cancel()
            if log:
                log.close()
            draw_map(points, path, f"map_{time.strftime('%H%M%S')}.png", cov=cov)


if __name__ == "__main__":
    from types import SimpleNamespace
    r = [1.0] * 360
    r[240:300] = [5.0] * 60                     # open only around +90 deg (index 270 of -180..180)
    fake = SimpleNamespace(ranges=r, angle_min=-math.pi, angle_increment=math.radians(1), range_min=0.1, range_max=10)
    assert abs(math.degrees(open_heading(fake)[0]) - 90) <= 10
    cv = Coverage()
    cv.wall[cv.cell((1.0, 0.0))[0], cv.cell((1.0, 0.0))[1]] = True     # wall 1 m ahead of a dog at the origin
    e = cv.ego(np.zeros(3))
    (r, c), = np.argwhere(e[..., 0])
    assert 52 <= r <= 55 and 63 <= c <= 64, (r, c)                      # ~1 m above the centre, not to the side
    cv.wall[:] = False
    cv.wall[cv.cell((0.0, 1.0))[0], cv.cell((0.0, 1.0))[1]] = True     # 1 m to the left: left of the centre
    assert np.argwhere(cv.ego(np.zeros(3))[..., 0])[0][1] < 60
    ps, far, near = PersonSearch(), [(0.45, 0.5, 0.55, 0.6)], [(0.1, 0.2, 0.9, 0.9)]
    assert ps.step(far, 0.0) is None and ps.step(far, 0.1) is None      # one or two sightings: keep exploring
    assert ps.step(far, 0.2)[0] > 0                                     # third in a row: walk to them
    assert ps.step([], 0.3) == ZERO and ps.step([], 5.0) is None        # missed frame: wait; gone 4 s: explore
    for t in (6.0, 6.1, 6.2):
        ps.step(near, t)
    assert ps.step(near, 6.3) == ZERO and not ps.found                  # close, but needs 3 close frames
    ps.step(near, 6.4)
    assert ps.found and ps.step([], 9.0) == ZERO                        # found: stays stopped
    assert not is_lying(None, None, (0.32, 0.1, 0.56, 0.49))          # far box reaching the top: a jacket, not lying
    ck = GoalClock()
    ck.start(0.0)
    assert not ck.due(np.zeros(3), math.pi, 10.0)                       # still turning slowly to face it: keep going
    assert not ck.due(np.r_[0, 0, math.pi], math.pi, 11.0) and ck.due(np.r_[0, 0, math.pi], math.pi, 14.5)
    assert np.allclose(odom_delta(np.array([1.0, 1.0, math.pi / 2]), np.array([1.0, 2.0, math.pi])),
                       (1.0, 0.0, math.pi / 2))                       # 1 m ahead (its +y is the dog's forward), +90 deg
    room_pts = np.random.default_rng(0).uniform(-4, 4, (400, 2))     # a 30 deg turn between two scans:
    th = math.radians(30)                                             # matching alone fails, the guess fixes it
    seen = room_pts @ np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    assert abs(math.degrees(icp2d(seen, room_pts)[2])) < 5                 # the old bug: turn lost
    assert abs(math.degrees(scan_step(seen, room_pts, (0.0, 0.0, th - 0.03))[2]) - 30) < 2
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("stopped")
