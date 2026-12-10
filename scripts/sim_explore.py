#!/usr/bin/env python3
"""2-D simulated room to test the explorer's steering in closed loop (no robot, no ROS).

Ideal pose, a 360-beam LiDAR by ray marching, the same pick_goal / steer / guard code as explore_map.py.
Prints how much of the floor each rule walks near in --time simulated seconds.
  python scripts/sim_explore.py --time 600
  python scripts/sim_explore.py --room map_130930.npz          # a real room saved by explore_map.py
"""
import argparse
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from explore_map import Coverage, GoalClock, pick_goal, steer, view_cone  # noqa: E402
from mcap_to_lerobot import scan_points  # noqa: E402
from vla_foxglove import guard, sector_min  # noqa: E402

RES = 0.05


def room(name="office"):
    """Occupancy grid (True = blocked), 0.05 m cells, origin at cell (0, 0). Start pose returned too."""
    if name == "office":                         # 9 x 6 m room, a desk row, a cupboard, a wall stub
        g = np.zeros((int(9 / RES), int(6 / RES)), bool)
        g[[0, -1], :] = g[:, [0, -1]] = True
        for x0, y0, x1, y1 in [(2.0, 2.4, 6.5, 3.2), (7.6, 0.0, 9.0, 1.2), (4.0, 4.6, 4.3, 6.0), (0.0, 5.0, 1.2, 6.0)]:
            g[int(x0 / RES):int(x1 / RES), int(y0 / RES):int(y1 / RES)] = True
        return g, np.array([1.0, 1.0, 0.0])
    if name == "lshape":                         # 10 x 8 m with the top-right 5 x 4 m block missing
        g = np.zeros((int(10 / RES), int(8 / RES)), bool)
        g[[0, -1], :] = g[:, [0, -1]] = True
        g[int(5 / RES):, int(4 / RES):] = True
        g[int(2 / RES):int(3 / RES), int(1.5 / RES):int(2.5 / RES)] = True
        return g, np.array([1.0, 1.0, 0.5])
    if name == "clutter":                        # 8 x 7 m, 14 chair-sized boxes at fixed random spots
        g = np.zeros((int(8 / RES), int(7 / RES)), bool)
        g[[0, -1], :] = g[:, [0, -1]] = True
        rng = np.random.default_rng(3)
        for x, y in rng.uniform([1.5, 1.5], [7.0, 6.0], (14, 2)):
            g[int(x / RES):int((x + 0.5) / RES), int(y / RES):int((y + 0.5) / RES)] = True
        return g, np.array([0.8, 0.8, 0.8])
    if name.startswith("random"):                # random<seed>: 5-11 x 4-8 m, maybe a dividing wall with a door,
        rng = np.random.default_rng(int(name[6:]))  # 2-12 furniture boxes
        X, Y = rng.uniform(5, 11), rng.uniform(4, 8)
        g = np.zeros((int(X / RES), int(Y / RES)), bool)
        g[[0, -1], :] = g[:, [0, -1]] = True
        if rng.random() < 0.5:
            wx = int(rng.uniform(0.35, 0.65) * X / RES)
            door = rng.uniform(0.6, Y - 1.8)
            g[wx:wx + 3, :] = True
            g[wx:wx + 3, int(door / RES):int((door + 1.2) / RES)] = False
        for _ in range(rng.integers(2, 13)):
            x, y = rng.uniform(0, X), rng.uniform(0, Y)
            w, h = rng.uniform(0.3, 2.0), rng.uniform(0.3, 1.0)
            g[int(x / RES):int((x + w) / RES), int(y / RES):int((y + h) / RES)] = True
        from scipy.ndimage import binary_dilation, label
        ok = ~binary_dilation(g, iterations=int(0.5 / RES))
        lab, _ = label(ok)
        big = np.bincount(lab[ok]).argmax() if ok.any() else 0
        cells = np.argwhere(lab == big) if big else np.argwhere(ok)
        i, j = cells[rng.integers(len(cells))]
        return g, np.array([(i + 0.5) * RES, (j + 0.5) * RES, rng.uniform(-math.pi, math.pi)])
    if name.endswith(".npz"):                    # a real room: LiDAR points + path saved by explore_map.py
        from scipy.ndimage import binary_closing, binary_opening, median_filter
        z = np.load(name)
        pts, path = z["points"], z["path"]
        if "free" in z:                          # walked map: the free/wall grid the mapper built from every scan
            k = int(round(float(z["grid_res"]) / RES))
            g = np.kron(z["wall"] | ~z["free"], np.ones((k, k), bool))   # never-seen space counts as wall
            g = np.pad(g, 2, constant_values=True)
            lo = z["grid_origin"] - 2 * RES
            st = np.array([*(path[0] - lo), 0.0])
            i, j = (st[:2] / RES).astype(int)
            g[max(0, i - 6):i + 7, max(0, j - 6):j + 7] = False   # the dog stood here, whatever the grid says
            return g, st
        lo =np.minimum(pts.min(0), path.min(0)) - 0.5
        hits = np.zeros(tuple(((np.maximum(pts.max(0), path.max(0)) + 0.5 - lo) / RES).astype(int) + 1), int)
        np.add.at(hits, tuple(((pts - lo) / RES).astype(int).T), 1)
        g = binary_opening(hits >= 2, np.ones((2, 2)))        # drop single stray returns and 5 cm specks
        g = binary_closing(g, iterations=2)                    # join dotted walls (gaps up to ~0.2 m)
        # ponytail: one viewpoint (path[0]); beyond the farthest return in each 1-degree sector is unknown = wall.
        # A map walked from several spots needs per-scan visibility instead.
        rel = pts - path[0]
        rel = rel[np.hypot(*rel.T) > 0.35]                     # the dog's own legs and body reflect near it
        ang = ((np.arctan2(rel[:, 1], rel[:, 0]) + math.pi) / (2 * math.pi) * 360).astype(int) % 360
        far = np.zeros(360)
        np.maximum.at(far, ang, np.hypot(*rel.T))
        seen = np.nonzero(far)[0]                              # sectors with no return: take their neighbours'
        far = np.interp(np.arange(360), np.r_[seen - 360, seen, seen + 360], np.tile(far[seen], 3))
        far = median_filter(far, 7, mode="wrap") + 0.1
        ii, jj = np.indices(g.shape)
        cx, cy = (ii + 0.5) * RES + lo[0] - path[0][0], (jj + 0.5) * RES + lo[1] - path[0][1]
        cell_ang = ((np.arctan2(cy, cx) + math.pi) / (2 * math.pi) * 360).astype(int) % 360
        g |= np.hypot(cx, cy) > far[cell_ang]
        g &= np.hypot(cx, cy) > 0.35                           # the dog's own legs and body reflect near it
        g[[0, -1], :] = g[:, [0, -1]] = True
        return g, np.array([*(path[0] - lo), 0.0])
    raise ValueError(name)


def lidar(g, pose, n=360, rmax=8.0):
    a = pose[2] + np.linspace(-math.pi, math.pi, n, endpoint=False)
    d = np.arange(0.05, rmax, 0.02)
    xy = pose[:2] + d[None, :, None] * np.stack([np.cos(a), np.sin(a)], 1)[:, None, :]
    ij = np.floor(xy / RES).astype(int)
    out = (ij < 0).any(-1) | (ij[..., 0] >= g.shape[0]) | (ij[..., 1] >= g.shape[1])
    hit = out | g[np.clip(ij[..., 0], 0, g.shape[0] - 1), np.clip(ij[..., 1], 0, g.shape[1] - 1)]
    first = np.where(hit.any(1), hit.argmax(1), len(d) - 1)
    return SimpleNamespace(ranges=list(d[first]), angle_min=-math.pi, angle_increment=2 * math.pi / n,
                           range_min=0.1, range_max=rmax)


def run(g, start, sim_time, open_only=False, speed=0.4, max_w=0.5, stop_at=0.75, slow_at=1.3, dt=0.1, drift=0.0,
        seed=0, policy=None, on_step=None, act_noise=0.0, real_turn=False, look=0.0):
    """Returns (fraction of the true free floor walked near, seconds used, path).
    drift: the explorer gets a pose that drifts like scan matching (this share of each step's distance as error,
    plus a slow heading error); the score uses the true path.
    policy: callable (map image, previous command) -> command, e.g. explore_map.VlaExplorer, instead of the rule;
    the room is then done when Coverage.route finds no unvisited floor twice, checked every 3 s.
    on_step(map image, previous command, command) is called every tick (to record training data).
    real_turn: turn like our Go2 does (measured 10 Dec): nothing below ~0.25 rad/s, 0.2 rad/s when asked 0.5.
    act_noise: slowly varying error on the executed turn rate (rad/s), so recorded data also shows recoveries;
    on_step still gets the clean command as the label.
    look: search mode (Coverage look). Either way run.seen_at gives, per cell, when the camera (2.5 m) first saw it."""
    rng = np.random.default_rng(seed)
    from scipy.ndimage import binary_dilation
    body = binary_dilation(g, iterations=int(0.25 / RES))     # the dog's body (0.25 m radius) cannot enter walls
    pose, cov, bumps = start.copy(), Coverage(look=look), 0
    seen_at = np.full(g.shape, np.inf)
    est = start.copy()                                          # what scan matching would report
    prev, check_t, noise = (0.0, 0.0, 0.0), 0.0, 0.0
    goal_yaw, free, clock, nothing_new, path, t = pose[2], 0.0, GoalClock(), 0, [start[:2].copy()], 0.0  # picks at once
    while t < sim_time:
        s = lidar(g, pose)
        cov.add_scan(est, scan_points(s)[::2])
        cov.visit(est)
        ego = cov.ego(est) if (policy or on_step) else None
        if policy:
            if t - check_t > 3.0:
                check_t = t
                nothing_new = nothing_new + 1 if cov.route(est)[0] is None else 0
                if nothing_new >= 2:
                    break
            act = policy(ego, prev)
        else:
            if clock.due(est, goal_yaw, t):
                goal, free, nothing_new, covered = pick_goal(s, est, cov, nothing_new, open_only, walked=clock.walked)
                if covered:
                    break
                clock.start(t)
                goal_yaw = est[2] + goal
            act = steer(est, goal_yaw, free, speed, max_w)
        if on_step:
            on_step(ego, prev, act)
        prev = act
        if act_noise:
            noise = 0.9 * noise + rng.normal(0, act_noise * 0.44)       # stationary std = act_noise
            act = (act[0], act[1], act[2] + noise)
        ahead = sector_min(s.ranges, s.angle_min, s.angle_increment, 0.0, math.radians(35), s.range_min, s.range_max)
        vx, vy, wz = guard(*act, estop=False, cmd_age=0.0, scan_age=0.0, obstacle=ahead, max_v=speed, max_w=max_w,
                           stop_at=stop_at, slow_at=slow_at, scan_timeout=1.0)
        if real_turn:
            wz = math.copysign(max(0.0, abs(wz) - 0.25) * 0.8, wz)
        c, si = math.cos(pose[2]), math.sin(pose[2])
        nxt = pose + (dt * (c * vx - si * vy), dt * (si * vx + c * vy), dt * wz)
        i, j = int(nxt[0] / RES), int(nxt[1] / RES)
        if body[min(max(i, 0), g.shape[0] - 1), min(max(j, 0), g.shape[1] - 1)]:
            nxt[:2], bumps = pose[:2], bumps + 1                  # bumped: only the turn happens
        step, turn = np.hypot(*(nxt[:2] - pose[:2])), nxt[2] - pose[2]
        ce, se_ = math.cos(est[2]), math.sin(est[2])
        moved = np.array([math.cos(pose[2]), math.sin(pose[2])]) @ (nxt[:2] - pose[:2])   # body-frame forward step
        est += (ce * moved, se_ * moved, turn)
        est += (*(rng.normal(0, drift * step + 1e-9, 2)), rng.normal(0, drift * (step + 0.2 * abs(turn)) + 1e-9))
        c = view_cone(g, (int(pose[0] / RES), int(pose[1] / RES)), pose[2], 2.5 / RES)
        seen_at[c[:, 0], c[:, 1]] = np.minimum(seen_at[c[:, 0], c[:, 1]], t)
        pose = nxt
        path.append(pose[:2].copy())
        t += dt
    # score against the real free floor (cells at least 0.3 m from anything = places the dog can stand)
    standable = ~binary_dilation(g, iterations=int(0.3 / RES))
    walked = np.zeros_like(g)
    r = int(cov.reach / RES)
    for x, y in path[::5]:
        i, j = int(x / RES), int(y / RES)
        walked[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = True     # square reach, same for both rules
    run.bumps, run.seen_at, run.cov = bumps, seen_at, cov
    return float((walked & standable).sum()) / standable.sum(), t, np.array(path)


def make_data(out, rooms, sim_time):
    """Rule demos as a LeRobot dataset: map image in camera1 (like the real run feeds it), previous command as
    state, command as action. Half the rooms with pose drift, all with steering noise (labels stay clean)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from explore_map import EXPLORE_TASK
    vec = {"dtype": "float32", "shape": (3,), "names": ["vx", "vy", "wz"]}
    ds = LeRobotDataset.create(repo_id="go2/explore_sim", fps=10, root=out, robot_type="unitree_go2",
                               use_videos=True, features={
                                   "observation.images.camera1": {"dtype": "video", "shape": (128, 128, 3),
                                                                  "names": ["height", "width", "channels"]},
                                   "observation.state": vec, "action": vec})

    def add(ego, prev, act):
        ds.add_frame({"observation.images.camera1": ego, "observation.state": np.array(prev, np.float32),
                      "action": np.array(act, np.float32), "task": EXPLORE_TASK})
    for i in range(rooms):
        g, start = room(f"random{1000 + i}")
        frac, used, _ = run(g, start, sim_time, drift=0.03 * (i % 2), seed=i, on_step=add, act_noise=0.15)
        ds.save_episode()
        print(f"room {i}: {used * 10:.0f} frames, walked near {frac:.0%}", flush=True)
    ds.finalize()
    print(f"done: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=float, default=600.0)
    ap.add_argument("--random", type=int, default=0, help="test this many random rooms instead of the three fixed ones")
    ap.add_argument("--policy", help="SmolVLA to test closed loop against the rule (rooms random0.. are never trained on)")
    ap.add_argument("--make-data", metavar="OUT", help="write rule demos in rooms random1000.. as a LeRobot dataset")
    ap.add_argument("--rooms", type=int, default=80)
    ap.add_argument("--room", action="append", help="test in this room instead: office, random7, or a map_*.npz")
    a = ap.parse_args()
    if a.make_data:
        return make_data(a.make_data, a.rooms, a.time)
    if a.policy:
        from explore_map import VlaExplorer
        vla, res = VlaExplorer(a.policy), {"rule": [], "vla": []}
        for rname in a.room or [f"random{i}" for i in range(a.random or 12)]:
            g, start = room(rname)
            for name, pol in (("rule", None), ("vla", vla)):
                if pol:
                    pol.policy.reset()
                frac, used, _ = run(g, start, a.time, drift=0.03, policy=pol)
                res[name].append(frac)
                print(f"{rname:9s} {name}: walked near {frac:.0%} in {used:.0f} s"
                      f" ({run.bumps / 10:.0f} s pushing against something)", flush=True)
        for name, v in res.items():
            print(f"MEAN {name}: {np.mean(v):.0%} (worst {min(v):.0%})")
        return
    rooms = a.room or ([f"random{i}" for i in range(a.random)] if a.random else ["office", "lshape", "clutter"])
    rules = (("old: most open direction", True, 0.0), ("new: coverage map", False, 0.0),
             ("new, 3% pose drift", False, 0.03))
    res = {r[0]: [] for r in rules}
    for rname in rooms:
        g, start = room(rname)
        for name, oo, dr in rules:
            frac, used, _ = run(g, start, a.time, open_only=oo, drift=dr)
            res[name].append(frac)
            print(f"{rname:8s} {name:26s} walked near {frac:.0%} of the floor in {used:.0f} s"
                  f" ({run.bumps / 10:.0f} s pushing against something)", flush=True)
    for name, v in res.items():
        print(f"MEAN {name:26s} {np.mean(v):.0%}  (worst {min(v):.0%})")

if __name__ == "__main__":
    main()
