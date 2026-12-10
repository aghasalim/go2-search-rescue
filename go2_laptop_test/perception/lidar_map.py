#!/usr/bin/env python3
"""LiDAR room map + shortest path from the start point to every person the dog found. Runs on the LAPTOP, no ROS.

It reads the robot's foxglove_bridge (the same ws://ROBOT:8765 you open in Foxglove) and only listens:
  /point_cloud2              go2_ros2_sdk LiDAR voxel cloud (already in the odom frame) -> accumulated 3D map
                             (Howest lab Go2: /go2_01/points, or the 2D LaserScan /go2_01/scan when the bridge has no cloud)
  /odom                      robot pose -> start point, and where the camera was looking
  /perception/persons_json   yolo_person_node.py detections -> people on the map (camera bearing + LiDAR range)
and serves a dashboard at http://localhost:8080 (iPad on the same Wi-Fi: http://<laptop-ip>:8080):
2D map with the rescue tour start -> all people (most need of help first, shortest within each), plus a 3D point view. It never moves the dog.

  pip install numpy "websockets>=12" rosbags
  python lidar_map.py --url ws://ROBOT:8765
  python lidar_map.py --url ws://10.32.1.59:8765 --ns /go2_01 --port 8081   # Howest lab Go2 (topics under /go2_01)
  python lidar_map.py --load lidar_maps/map_20261204_143012.npz     # a saved map again, no robot
  python lidar_map.py --selftest                                     # planner check, no robot

In the dashboard: click the map = add a person by hand (click one again = remove), shift+click = move the start.
"Save" (and Ctrl+C) writes lidar_maps/map_*.npz (reload with --load) and map_*.ply (CloudCompare/MeshLab/Blender).
"""
import argparse, asyncio, base64, heapq, itertools, json, math, os, threading, time, types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="", help="foxglove_bridge on the robot, e.g. ws://192.168.12.1:8765")
ap.add_argument("--load", default="", help="open a saved map_*.npz instead of connecting")
ap.add_argument("--port", type=int, default=8080, help="dashboard port")
ap.add_argument("--out", default="lidar_maps", help="where Save writes maps")
ap.add_argument("--ns", default="", help="robot namespace put in front of the default topics, e.g. /go2_01 in the Howest lab")
ap.add_argument("--cloud-topic", default="", help="default: /point_cloud2 or /points, else /scan, else any PointCloud2 or LaserScan")
ap.add_argument("--odom-topic", default="", help="default: /odom, else any Odometry")
ap.add_argument("--persons-topic", default="", help="default: /perception/persons_json")
ap.add_argument("--cloud-every", type=float, default=1.0, help="take one 3D cloud every this many s (0 = all). The Go2 sends ~0.4 MB 8x/s, 26 Mbit/s over Wi-Fi: that stalled the iPad link")
ap.add_argument("--voxel", type=float, default=0.05, help="3D map voxel size (m); the Go2 voxel map is 5 cm")
ap.add_argument("--res", type=float, default=0.10, help="2D planning grid cell (m)")
ap.add_argument("--robot-radius", type=float, default=0.35, help="preferred clearance (m); closer costs extra")
ap.add_argument("--hfov", type=float, default=89.0, help="front camera horizontal FOV (deg), cameras/go2_v0_89deg.json")
ap.add_argument("--floor", type=float, default=None, help="floor height in the odom frame; default: estimated")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

# above the floor: lower = walkable, higher = it fits under (tables). The Go2 voxel floor is 15-25 cm thick (LiDAR noise,
# worst in rings 0.6-0.8 m around where the dog stood): 0.10 made those rings walls that fenced the dog in at the start
# (10 Dec replays: Search done after 0.2 s, every person unreachable). 0.175 lies between voxel layers, so 0.20 m and up is an
# obstacle: a lying body (0.2-0.25 m), bags, chair seats; a lone arm or leg on the floor no longer is
STEP_H, CLEAR_H = 0.175, 0.60
STOP = 1.0                    # path ends within this distance of a person
FOOT = 0.2                    # m around base_link inside the dog's body: where it has stood is floor, whatever the map says
MIN_HITS = 3                  # a detected person shows on the plan after this many frames (filters false positives)
SEVERITY = {"standing": 0, "sitting": 1, "lying": 2}  # need of help = rescue order; "person" (posture unknown) counts as 1
MERGE = 0.8                   # detections closer than this are the same person
STALE_S = 10.0                # a detection seen in fewer than MIN_HITS frames is dropped after this long (passers-by, false hits)
GROUND_MAX = 4.0              # "ground" range (camera angle only) beyond this is skipped: the dog's pitch makes it jump metres
CAM_FWD, CAM_H, CAM_PITCH = 0.30, 0.32, 3.0  # camera ahead of base, height, pitch down (deg): guesses, see camera json
UNSEEN_COST = 4.0             # unmapped cells are allowed but avoided
HALF_WIDTH = 0.16             # Go2 is 0.31 m wide: closer than this to an obstacle = blocked
NEAR_COST = 3.0               # cost factor between HALF_WIDTH and --robot-radius (keeps 0.8 m doors open)
WORLD_FRAMES = ("odom", "map", "world")
SCAN_Z, SCAN_MAX = 0.30, 8.0  # LaserScan hits become points this high (inside STEP_H..CLEAR_H = obstacle); beams > 8 m skipped
OFF, M21 = 1 << 20, (1 << 21) - 1

lock = threading.Lock()
S = {"keys": np.zeros(0, np.int64), "voxel": args.voxel, "robot": None, "start": None, "people": [], "next_id": 1,
     "status": "starting", "topics": {}, "clouds": 0, "dets": 0, "last_cloud": 0.0, "cloud_frame": "",
     "version": 0, "view": None, "trail": set()}  # trail: 10 cm cells the dog has stood on (odom)


def pack(ijk):
    ijk = ijk.astype(np.int64) + OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def unpack(keys, vox):
    return ((np.stack([(keys >> 42) & M21, (keys >> 21) & M21, keys & M21], 1) - OFF + 0.5) * vox).astype(np.float32)


# ------------------------------------------------------------------ incoming messages
def cloud_xyz(msg):
    f = {x.name: x for x in msg.fields}
    assert all(f[a].datatype == 7 for a in "xyz"), "x/y/z must be FLOAT32"
    dt = np.dtype({"names": list("xyz"), "formats": ["<f4"] * 3, "offsets": [f[a].offset for a in "xyz"],
                   "itemsize": msg.point_step})
    p = np.frombuffer(bytes(msg.data), dt, count=msg.width * msg.height)
    xyz = np.stack([p["x"], p["y"], p["z"]], 1)
    return xyz[np.isfinite(xyz).all(1)]


def scan_xyz(msg, vox):
    """2D LaserScan -> points the 3D voxel map understands: each hit as an obstacle point SCAN_Z high, the free ray in
    front of it as floor points (z = 0), so the planner knows what was seen. Sensor frame, x forward, y left."""
    r = np.asarray(msg.ranges, np.float32)
    a = msg.angle_min + np.arange(len(r), dtype=np.float32) * msg.angle_increment
    ok = np.isfinite(r) & (r > 0.1) & (r < SCAN_MAX)  # inf = no echo: unknown, not free
    r, a = r[ok], a[ok]
    d = np.arange(0, SCAN_MAX, vox, dtype=np.float32)[None, :]
    free = d < r[:, None] - vox
    dd, aa = np.broadcast_to(d, free.shape)[free], np.broadcast_to(a[:, None], free.shape)[free]
    hits = np.c_[r * np.cos(a), r * np.sin(a), np.full(len(r), SCAN_Z, np.float32)]
    return np.vstack([hits, np.c_[dd * np.cos(aa), dd * np.sin(aa), np.zeros(len(dd), np.float32)]]).astype(np.float32)


def on_cloud(msg):
    # shortcut: obstacles are never cleared, so someone walking past leaves a trail; add ray clearing if that spoils maps
    with lock:
        robot, vox = S["robot"], S["voxel"]
    xyz, frame = scan_xyz(msg, vox) if hasattr(msg, "ranges") else cloud_xyz(msg), msg.header.frame_id
    if frame.split("/")[-1] not in WORLD_FRAMES:  # "go2_01/odom" is a world frame too
        if robot is None:
            return
        # shortcut: a sensor-frame cloud is placed as if the LiDAR sat level at the robot centre; fine for
        # go2_ros2_sdk /point_cloud2 (already odom) and /scan (base_link). For raw /utlidar/cloud add the real mount transform here.
        c, s = math.cos(robot[2]), math.sin(robot[2])
        xyz = xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32) + np.array([robot[0], robot[1], 0], np.float32)
    k = np.unique(pack(np.round(xyz / vox)))  # round, not floor: Go2 points sit on the 5 cm grid and float32 0.65 = 0.6499999 would floor into the wrong voxel
    with lock:
        S["keys"] = np.union1d(S["keys"], k)
        S["clouds"] += 1
        S["last_cloud"], S["cloud_frame"] = time.time(), frame
        S["version"] += 1


def on_odom(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    pose = [p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]
    with lock:
        S["robot"] = pose
        S["trail"].add((round(p.x, 1), round(p.y, 1)))
        if S["start"] is None:  # where the dog was put down = start point
            S["start"] = pose[:2]
            S["version"] += 1


def floor_of(xyz):
    """Middle of the floor slab. The Go2 voxel floor is ~3 voxels (15 cm) thick, so its bottom (a low percentile) put the
    slab's top layer at STEP_H and turned the whole floor into obstacles (seen in every map of 2026-12-04)."""
    if args.floor is not None:
        return args.floor
    z = xyz[:, 2]
    return float(np.median(z[z < np.percentile(z, 2) + 0.25]))


def locate(robot, xyz, floor, box, w, h):
    """Person position on the map from its box: bearing from the camera, range from LiDAR points in that
    direction (fallback: the box bottom touches the floor)."""
    f = (w / 2) / math.tan(math.radians(args.hfov) / 2)
    x, y, yaw = robot
    cx, cy = x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw)
    x1, y1, x2, y2 = box
    q = (x2 - x1) / 4  # middle half of the box: less background
    a1, a2 = math.atan2(w / 2 - (x1 + q), f), math.atan2(w / 2 - (x2 - q), f)
    mid, half = (a1 + a2) / 2, max((a1 - a2) / 2, math.radians(1.5))
    d = xyz[:, :2] - (cx, cy)
    r = np.hypot(d[:, 0], d[:, 1])
    ang = (np.arctan2(d[:, 1], d[:, 0]) - yaw - mid + math.pi) % (2 * math.pi) - math.pi
    z = xyz[:, 2] - floor
    sel = (np.abs(ang) < half) & (r > 0.3) & (r < 10) & (z > STEP_H) & (z < 1.9)  # lying body ~0.2-0.25 m
    if sel.sum() >= 5:
        rng, how = float(np.percentile(r[sel], 10)) + 0.15, "lidar"  # +0.15: body centre, not its surface
    else:
        below = math.atan2(y2 - h / 2, f) + math.radians(CAM_PITCH)
        if below < 0.03:
            return None
        rng, how = CAM_H / math.tan(below), "ground"
        if rng > GROUND_MAX:
            return None
    return cx + rng * math.cos(yaw + mid), cy + rng * math.sin(yaw + mid), how


def on_persons(msg):
    js = json.loads(msg.data)
    with lock:
        S["dets"] += 1
        robot, keys, vox = S["robot"], S["keys"], S["voxel"]
        n = len(S["people"])
        S["people"] = tidy(S["people"], time.time())
        S["version"] += n != len(S["people"])
    if robot is None or not js.get("persons"):
        return
    xyz = unpack(keys, vox) if len(keys) else np.zeros((0, 3), np.float32)
    floor = floor_of(xyz) if len(xyz) else 0.0
    for p in js["persons"]:
        got = locate(robot, xyz, floor, p["box"], js["width"], js["height"])
        if got:
            add_person(got[0], got[1], p.get("posture", "person"), p.get("score", 0.0), got[2])


def tidy(people, now):
    """Detections that drifted within MERGE of each other become one person (the one seen most keeps the lowest id);
    one-off detections (< MIN_HITS frames, not seen for STALE_S) go. People placed by hand are never touched."""
    out = []
    for p in sorted(people, key=lambda p: -p["hits"]):  # strongest first: they absorb the weak ones
        if p["how"] != "manual":
            if p["hits"] < MIN_HITS and now - p.get("t", 0.0) > STALE_S:
                continue
            q = next((q for q in out if q["how"] != "manual" and math.hypot(q["x"] - p["x"], q["y"] - p["y"]) < MERGE), None)
            if q:
                n = q["hits"] + p["hits"]
                q["x"], q["y"] = (q["x"] * q["hits"] + p["x"] * p["hits"]) / n, (q["y"] * q["hits"] + p["y"] * p["hits"]) / n
                q.update(hits=n, id=min(q["id"], p["id"]), t=max(q.get("t", 0.0), p.get("t", 0.0)), score=max(q["score"], p["score"]))
                continue
        out.append(p)
    return sorted(out, key=lambda p: p["id"])


def add_person(x, y, posture, score, how):
    with lock:
        S["version"] += 1
        near = [p for p in S["people"] if how != "manual" and p["how"] != "manual" and math.hypot(p["x"] - x, p["y"] - y) < MERGE]
        if near:
            p = min(near, key=lambda p: math.hypot(p["x"] - x, p["y"] - y))  # the closest, not the first in the list
            n = min(p["hits"], 20)  # capped so the estimate keeps improving as the dog gets closer
            p["x"], p["y"] = (p["x"] * n + x) / (n + 1), (p["y"] * n + y) / (n + 1)
            p["hits"] += 1
            if posture != "person" or p["posture"] == "person":  # "posture unknown" (a close-up) keeps what was known
                p["posture"] = posture
            p["score"], p["how"], p["t"] = max(p["score"], score), how, time.time()
        else:
            S["people"].append({"id": S["next_id"], "x": x, "y": y, "posture": posture, "score": score,
                                "hits": 1, "how": how, "t": time.time()})
            S["next_id"] += 1
        S["people"] = tidy(S["people"], time.time())


# ------------------------------------------------------------------ map + planning
def dilate(m, r):
    out, (H, W) = m.copy(), m.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] |= \
                    m[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def dijkstra(cost, src, goals):
    """cost: 2D array with an inf border. goals: list of sets of flat cells.
    Returns prev (dict) and per goal (nearest cell, distance) or None; stops when every goal is reached."""
    W = cost.shape[1]
    c = cost.ravel().tolist()
    nb = [(1, 1.0), (-1, 1.0), (W, 1.0), (-W, 1.0), (W + 1, 1.4142), (W - 1, 1.4142), (1 - W, 1.4142), (-1 - W, 1.4142)]
    owner = {}
    for i, g in enumerate(goals):
        for cell in g:
            owner.setdefault(cell, []).append(i)
    dist, prev, done, hit, left = {src: 0.0}, {}, set(), [None] * len(goals), len(goals)
    pq = [(0.0, src)]
    while pq and left:
        d, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        for i in owner.get(u, ()):
            if hit[i] is None:
                hit[i], left = (u, d), left - 1
        cu = c[u]
        for o, s in nb:
            v = u + o
            cv = c[v]
            if cv == math.inf:
                continue
            nd = d + s * (cu + cv) / 2
            if nd < dist.get(v, math.inf):
                dist[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))
    return prev, hit


def trace(prev, cell):
    out = [cell]
    while cell in prev:
        cell = prev[cell]
        out.append(cell)
    return out[::-1]


def build(keys, vox, people, start, robot, trail=()):
    """Occupancy grid from the voxels, then the rescue tour start -> every confirmed person: most need of help first
    (SEVERITY), the shortest walk among the orders that keep that."""
    res = args.res
    xyz = unpack(keys, vox)
    floor = floor_of(xyz)
    start = start or (robot[:2] if robot else [0.0, 0.0])
    extra = np.array([start] + [[p["x"], p["y"]] for p in people] + ([robot[:2]] if robot else []), np.float32)
    lo = np.minimum(xyz[:, :2].min(0), extra.min(0)) - 1.0
    hi = np.maximum(xyz[:, :2].max(0), extra.max(0)) + 1.0
    nx, ny = (int((hi - lo)[0] / res) + 1, int((hi - lo)[1] / res) + 1)
    ix = ((xyz[:, 0] - lo[0]) / res).astype(int)
    iy = ((xyz[:, 1] - lo[1]) / res).astype(int)
    z = xyz[:, 2] - floor
    seen = np.zeros((ny, nx), bool)
    seen[iy, ix] = True
    obst = np.zeros((ny, nx), bool)
    ob = (z > STEP_H) & (z < CLEAR_H)
    obst[iy[ob], ix[ob]] = True
    # the dog's own footprint is floor: the 10 Dec map 104836 had a line of obstacle voxels through the start (a trail; the
    # map never clears), and the dog, standing on it, could neither plan nor walk out (replay: 2 of 9 people reached, 4 % searched)
    walked = np.zeros((ny, nx), bool)
    for x, y in trail:
        c, r = int((x - lo[0]) / res), int((y - lo[1]) / res)
        if 0 <= r < ny and 0 <= c < nx:
            walked[r, c] = True
    walked = dilate(walked, int(round(FOOT / res)))
    obst &= ~walked
    seen |= walked
    top = np.zeros((ny, nx), np.uint8)  # highest point per cell in cm above the floor (ceiling > 1.8 m left out): the dashboard's relief
    lo_h = z < 1.8
    np.maximum.at(top, (iy[lo_h], ix[lo_h]), np.clip(z[lo_h] * 100, 0, 255).astype(np.uint8))
    near = dilate(obst, int(round(args.robot_radius / res)))
    blocked = dilate(obst, int(round(HALF_WIDTH / res)))
    code = seen.astype(np.uint8)  # 0 not mapped, 1 free, 2 near obstacles, 3 blocked, 4 obstacle
    code[near & seen] = 2  # only mapped floor: unmapped cells behind a wall are not floor near it (the AI searched there)
    code[blocked] = 3
    code[obst] = 4

    cost = np.where(seen, 1.0, UNSEEN_COST)
    cost[near] *= NEAR_COST
    cost[blocked] = math.inf
    cost = np.pad(cost, 1, constant_values=math.inf)  # border so neighbours never leave the grid
    W = nx + 2

    def cell(x, y):
        return int((y - lo[1]) / res) + 1, int((x - lo[0]) / res) + 1

    def xy(flat):
        r, c = divmod(flat, W)
        return [round(float(lo[0] + (c - 0.5) * res), 3), round(float(lo[1] + (r - 0.5) * res), 3)]

    free = np.isfinite(cost)
    rr, cc = np.nonzero(free)
    plan = {"order": [], "path": [], "legs": [], "total": 0.0, "unreachable": [], "note": ""}
    if not len(rr):
        plan["note"] = "no free space mapped yet"
    else:
        sr, sc = cell(*start)
        i = int(np.argmin((rr - sr) ** 2 + (cc - sc) ** 2))  # start inside an obstacle margin: nearest free cell
        src = int(rr[i] * W + cc[i])
        targets = [p for p in people if p["how"] == "manual" or p["hits"] >= MIN_HITS]
        goals = []
        for p in targets:
            pr, pc = cell(p["x"], p["y"])
            near = (rr - pr) ** 2 + (cc - pc) ** 2 <= (STOP / res) ** 2
            goals.append(set((rr[near] * W + cc[near]).tolist()))
        prev0, hit0 = dijkstra(cost, src, goals)
        ok = [k for k in range(len(targets)) if hit0[k]]
        plan["unreachable"] = [targets[k]["id"] for k in range(len(targets)) if not hit0[k]]
        goal = {k: hit0[k][0] for k in ok}  # stop cell per person: the one nearest the start (keeps legs joined)
        D, P = {}, {}
        for k in ok:
            D[(-1, k)], P[(-1, k)] = hit0[k][1], (prev0, goal[k])
            pk, hk = dijkstra(cost, goal[k], [{goal[j]} for j in ok])
            for j, h in zip(ok, hk):
                if h:
                    D[(k, j)], P[(k, j)] = h[1], (pk, goal[j])
        if ok:
            def length(order):
                legs = list(zip((-1,) + order[:-1], order))
                return sum(D.get(l, math.inf) for l in legs)
            sev = {k: SEVERITY.get(targets[k].get("posture"), 1) for k in ok}
            if len(ok) <= 7:
                order = min(itertools.permutations(ok), key=lambda o: ([-sev[k] for k in o], length(o)))
            else:  # shortcut: greedy nearest-next for many people, exact order needs too many permutations
                order, at, todo = [], -1, set(ok)
                while todo:
                    at = min(todo, key=lambda j: (-sev[j], D.get((at, j), math.inf)))
                    order.append(at)
                    todo.remove(at)
                order = tuple(order)
            path = []
            for a, b in zip((-1,) + order[:-1], order):
                if (a, b) not in P:
                    break
                prev, end = P[(a, b)]
                cells = trace(prev, end)
                path += [xy(c) for c in cells]
                plan["legs"].append(round(D[(a, b)] * res, 2))
                plan["order"].append(targets[b]["id"])
            plan["path"], plan["total"] = path, round(sum(plan["legs"]), 2)
    return {"grid": {"w": nx, "h": ny, "res": res, "ox": float(lo[0]), "oy": float(lo[1]),
                     "data": base64.b64encode(code.tobytes()).decode(), "top": base64.b64encode(top.tobytes()).decode()},
            "floor": round(floor, 3), "start": [float(start[0]), float(start[1])], "plan": plan,
            "points": int(len(keys)), "people": people}


def planner_loop():
    last = None
    while True:
        with lock:
            sig = S["version"]
            keys, vox, start, robot = S["keys"], S["voxel"], S["start"], S["robot"]
            people, trail = [dict(p) for p in S["people"]], list(S["trail"])
        if sig != last and len(keys):
            t = time.time()
            try:
                view = build(keys, vox, people, start, robot, trail)
                view["build_s"] = round(time.time() - t, 2)
            except Exception as e:  # keep serving the last good view
                print("planning failed:", repr(e))
                view = None
            with lock:
                S["view"] = view or S["view"]
            last = sig
        time.sleep(1.0)


# ------------------------------------------------------------------ save / load
def save():
    os.makedirs(args.out, exist_ok=True)
    fn = os.path.join(args.out, time.strftime("map_%Y%m%d_%H%M%S"))
    with lock:
        keys, vox, people, start, trail = S["keys"], S["voxel"], [dict(p) for p in S["people"]], S["start"], sorted(S["trail"])
    np.savez_compressed(fn + ".npz", keys=keys, voxel=vox, people=json.dumps(people), start=json.dumps(start),
                        trail=np.array(trail, np.float32).reshape(-1, 2))
    xyz = unpack(keys, vox)
    with open(fn + ".ply", "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n".encode())
        f.write(xyz.astype("<f4").tobytes())
    print(f"saved {fn}.npz and .ply ({len(xyz)} points)")
    return fn


def load(path):
    z = np.load(path)
    people = tidy(json.loads(str(z["people"])), math.inf)  # maps saved before 2026-12-09 still hold the duplicates
    with lock:
        S.update(keys=z["keys"], voxel=float(z["voxel"]), people=people, start=json.loads(str(z["start"])),
                 trail={(round(float(x), 1), round(float(y), 1)) for x, y in z["trail"]} if "trail" in z.files else set(),
                 next_id=max([p["id"] for p in people], default=0) + 1, status=f"loaded {path}")
        S["version"] += 1


# ------------------------------------------------------------------ Foxglove WebSocket client (read-only)
async def reader():
    import websockets
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    ns = args.ns.rstrip("/")
    want = {  # kind: (preferred topics, schema it must have, any topic of that schema is ok)
        "cloud": ([args.cloud_topic] if args.cloud_topic else
                  [ns + t for t in ("/point_cloud2", "/points", "/utlidar/cloud_deskewed", "/utlidar/cloud", "/scan")],
                  ("PointCloud2", "LaserScan"), not args.cloud_topic),
        "odom": ([args.odom_topic] if args.odom_topic else [ns + t for t in ("/odom", "/utlidar/robot_odom")],
                 "Odometry", not args.odom_topic),
        "persons": ([args.persons_topic or ns + "/perception/persons_json"], "String", False)}
    handlers = {"cloud": on_cloud, "odom": on_odom, "persons": on_persons}
    while True:
        try:
            S["status"] = f"connecting to {args.url}"
            print(S["status"])
            async with websockets.connect(args.url, subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"],
                                          max_size=None, open_timeout=10, ping_interval=None) as ws:
                chans, subs, picked, nid, again = {}, {}, {}, itertools.count(1), None
                S["topics"], S["status"] = {}, "connected"

                async def resubscribe(cid, entry):  # the next 3D cloud, --cloud-every s later
                    await asyncio.sleep(args.cloud_every)
                    sid = next(nid)
                    subs[sid] = entry
                    try:
                        await ws.send(json.dumps({"op": "subscribe", "subscriptions": [{"id": sid, "channelId": cid}]}))
                    except Exception:  # connection gone: the reconnect subscribes again
                        pass
                async for raw in ws:
                    if isinstance(raw, str):
                        m = json.loads(raw)
                        if m.get("op") != "advertise":
                            continue
                        for c in m["channels"]:
                            chans[c["topic"]] = c
                        new = []
                        for kind, (names, schema, anyok) in want.items():
                            if kind in picked:
                                continue
                            cands = [t for t in names if t in chans and chans[t]["schemaName"].endswith(schema)]
                            cands += [t for t, c in chans.items()
                                      if anyok and t.startswith(ns + "/") and c["schemaName"].endswith(schema)]
                            if cands:
                                t, sid = cands[0], next(nid)
                                name = chans[t]["schemaName"]
                                subs[sid] = (kind, name if "/msg/" in name else name.replace("/", "/msg/"))
                                picked[kind] = t
                                new.append({"id": sid, "channelId": chans[t]["id"]})
                                print(f"{kind}: subscribed to {t} ({name})")
                        if new:
                            await ws.send(json.dumps({"op": "subscribe", "subscriptions": new}))
                        S["topics"] = dict(picked)
                        missing = [k for k in want if k not in picked]
                        if missing:
                            print(f"not advertised (yet): {missing}. Topics seen: "
                                  f"{sorted((t, c['schemaName']) for t, c in chans.items())}")
                        continue
                    if raw[0] != 1:  # 1 = messageData: u32 subscription id, u64 time, CDR payload
                        continue
                    sid = int.from_bytes(raw[1:5], "little")
                    kind, schema = subs.get(sid, (None, None))
                    if kind == "cloud" and args.cloud_every > 0 and schema.endswith("PointCloud2"):
                        # one cloud, then unsubscribe until the next: the bridge drops its subscription to the robot
                        # meanwhile, so the clouds stop crossing the Wi-Fi (a 2D scan is small: every one is kept)
                        entry = subs.pop(sid)
                        await ws.send(json.dumps({"op": "unsubscribe", "subscriptionIds": [sid]}))
                        again = asyncio.get_running_loop().create_task(resubscribe(chans[picked["cloud"]]["id"], entry))
                    if kind:
                        try:
                            handlers[kind](ts.deserialize_cdr(bytes(raw[13:]), schema))
                        except Exception as e:
                            print(f"{kind} message failed: {e!r}")
        except Exception as e:
            S["status"] = f"connection problem: {e!r}; retrying"
            print(S["status"])
            await asyncio.sleep(2)


# ------------------------------------------------------------------ dashboard server
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lidar_dashboard.html")


def cloud_bytes():
    with lock:
        keys, vox, view = S["keys"], S["voxel"], S["view"]
    xyz = unpack(keys, vox)
    if view:
        xyz[:, 2] -= view["floor"]  # dashboard gets heights above the floor
    step = max(1, -(-len(xyz) // 80000))  # at most 80k points per refresh (iPad over Wi-Fi)
    return xyz[::step].astype("<f4").tobytes()


def command(c):
    op = c.get("op")
    if op == "start_here":
        with lock:
            if S["robot"]:
                S["start"] = S["robot"][:2]
    elif op == "set_start":
        with lock:
            S["start"] = [c["x"], c["y"]]
    elif op == "toggle":  # click: remove the person under the click, else add one by hand
        with lock:
            near = [p for p in S["people"] if math.hypot(p["x"] - c["x"], p["y"] - c["y"]) < 0.5]
            S["people"] = [p for p in S["people"] if p not in near]
        if not near:
            add_person(c["x"], c["y"], "person", 1.0, "manual")
    elif op == "clear":
        with lock:
            S["people"] = [p for p in S["people"] if p["how"] == "manual"]
    elif op == "save":
        return {"saved": save()}
    elif op == "reset":  # new map from where the dog stands; the old one is saved first, so a stray tap loses nothing
        saved = save() if len(S["keys"]) else None
        with lock:
            S.update(keys=np.zeros(0, np.int64), people=[], next_id=1, view=None, start=S["robot"][:2] if S["robot"] else None,
                     trail=set())
            S["version"] += 1
        return {"saved": saved}
    with lock:
        S["version"] += 1
    return {"ok": True}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")  # go2_dashboard (served on :8080) reads /state
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]  # the dashboard sends ?t=ACCESS_WORD (checked by controller/server.py)
        if path == "/":
            with open(HTML, "rb") as f:
                self.send(f.read(), "text/html; charset=utf-8")
        elif path == "/state":
            with lock:
                st = {k: S[k] for k in ("robot", "status", "topics", "clouds", "dets", "cloud_frame", "version")}
                st["cloud_age"] = round(time.time() - S["last_cloud"], 1) if S["last_cloud"] else None
                st["view"] = S["view"]
            self.send(json.dumps(st).encode(), "application/json")
        elif path == "/cloud":
            self.send(cloud_bytes(), "application/octet-stream")
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            reply = command(json.loads(self.rfile.read(n) or b"{}"))
        except (KeyError, TypeError, ValueError) as e:
            self.send_error(400, str(e))
            return
        self.send(json.dumps(reply).encode(), "application/json")


def selftest():
    """Two rooms joined by a door, start in the left room, one person in each room."""
    vox = 0.05
    g = np.mgrid[0:8:vox, 0:4:vox].reshape(2, -1).T
    floor = np.c_[g, np.zeros(len(g))]
    wall = []
    for z in np.arange(0.0, 1.0, vox):
        wall += [[x, y, z] for x in np.arange(0, 8, vox) for y in (0.0, 3.95)]
        wall += [[x, y, z] for y in np.arange(0, 4, vox) for x in (0.0, 7.95)]
        wall += [[4.0, y, z] for y in np.arange(0, 4, vox) if not 2.9 < y < 3.7]  # 0.75 m door, y 2.95..3.7
    xyz = np.vstack([floor, wall]).astype(np.float32)
    keys = np.unique(pack(np.round(xyz / vox)))
    people = [{"id": 1, "x": 6.5, "y": 1.0, "how": "manual", "hits": 1},
              {"id": 2, "x": 2.5, "y": 1.0, "how": "lidar", "hits": 5},
              {"id": 3, "x": 2.0, "y": 2.0, "how": "lidar", "hits": 1}]  # too few hits: ignored
    v = build(keys, vox, people, [1.0, 1.0], None)
    p = v["plan"]
    assert p["order"] == [2, 1], p["order"]
    people[0]["posture"] = "lying"  # the far one needs help most: first, then the near one (posture unknown)
    assert build(keys, vox, people, [1.0, 1.0], None)["plan"]["order"] == [1, 2]
    post = np.unique(pack(np.round(np.array([[2.0, 2.0, z] for z in np.arange(0.2, 0.6, vox)], np.float32) / vox)))
    g2 = lambda trail: build(np.union1d(keys, post), vox, [], [1.0, 1.0], None, trail)["grid"]
    at = lambda g: [base64.b64decode(g["data"])[(int((2.0 - g["oy"]) / g["res"]) + dr) * g["w"] + int((2.0 - g["ox"]) / g["res"]) + dc]
                    for dr in (-1, 0, 1) for dc in (-1, 0, 1)]  # the 3 x 3 cells around a 5 cm post
    assert max(at(g2([]))) == 4 and max(at(g2([(2.0, 2.0)]))) == 1, "where the dog stood is floor"
    assert all(np.hypot(x - 4.0, y - 3.3) < 0.6 for x, y in p["path"] if abs(x - 4.0) < 0.06), "must pass the door"
    assert 0.3 < p["legs"][0] < 1.0 and 5.0 < p["legs"][1] < 8.0, p["legs"]  # ~0.5 m to stop, then via the door
    # LaserScan: beam 0 hits 2 m ahead, beam 1 no echo, beam 2 too close, beam 3 hits 1 m to the right
    sc = scan_xyz(types.SimpleNamespace(ranges=[2.0, math.inf, 0.05, 1.0], angle_min=0.0, angle_increment=math.pi / 2), vox)
    hits, fl = sc[sc[:, 2] > 0], sc[sc[:, 2] == 0]
    assert np.allclose(sorted(hits[:, :2].round(3).tolist()), [[0, -1], [2, 0]], atol=1e-3), hits
    assert len(fl) == 39 + 19 and fl[:, 0].max() < 1.95 and fl[:, 1].min() > -0.95, (len(fl), fl.min(0), fl.max(0))
    # people: drifted-together detections merge, stale one-offs go, hand-placed ones stay
    ppl = [{"id": 1, "x": 0.0, "y": 0.0, "hits": 50, "how": "lidar", "score": .9, "t": 0.0},
           {"id": 2, "x": 0.3, "y": 0.0, "hits": 10, "how": "lidar", "score": .8, "t": 0.0},
           {"id": 3, "x": 5.0, "y": 0.0, "hits": 1, "how": "lidar", "score": .5, "t": 0.0},
           {"id": 4, "x": 5.0, "y": 0.0, "hits": 1, "how": "lidar", "score": .5, "t": 95.0},
           {"id": 5, "x": 0.1, "y": 0.0, "hits": 1, "how": "manual", "score": 1, "t": 0.0}]
    got = tidy(ppl, 100.0)
    assert [(q["id"], q["hits"]) for q in got] == [(1, 60), (4, 1), (5, 1)], got
    assert abs(got[0]["x"] - 0.05) < 1e-9, got[0]
    slab = np.c_[np.zeros((300, 2)), np.repeat([-0.025, 0.025, 0.075], 100)]  # 3-voxel-thick floor, as the Go2 gives
    assert abs(floor_of(slab) - 0.025) < 1e-6, floor_of(slab)
    top = np.frombuffer(base64.b64decode(v["grid"]["top"]), np.uint8).reshape(v["grid"]["h"], v["grid"]["w"])
    assert 90 <= top.max() <= 100 and top[15, 30] < 10, (top.max(), top[15, 30])  # 1 m walls, open floor in the room
    print("selftest ok:", p["order"], p["legs"], "build", v["grid"]["w"], "x", v["grid"]["h"], "scan", len(hits), "+", len(fl))


def main():
    if args.selftest:
        return selftest()
    if not args.url and not args.load:
        raise SystemExit("give --url ws://ROBOT:8765 (the address you use in Foxglove) or --load map.npz")
    if args.load:
        load(args.load)
    else:
        import rosbags, websockets  # noqa: F401  fail here, not silently in the reader thread
        threading.Thread(target=lambda: asyncio.run(reader()), daemon=True).start()
    threading.Thread(target=planner_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"dashboard: http://localhost:{args.port}   (Ctrl+C saves the map and quits)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    if len(S["keys"]) and not args.load:
        save()


if __name__ == "__main__":
    main()
