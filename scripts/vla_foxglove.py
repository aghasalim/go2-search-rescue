#!/usr/bin/env python3
"""Run the SmolVLA driver from any laptop (Mac too) on the robot Wi-Fi, without ROS.

Talks to the robot's Foxglove bridge (ws://<robot>:8765): camera and LiDAR in, cmd_vel out.
The safety rule of our ROS safety guard (go2_nav/geometry.py) runs here on the robot's scan,
because no ROS guard node runs in this setup. Dry run by default: it only logs.

  python scripts/vla_foxglove.py ~/smolvla_go2_scan_v1                 # log only
  python scripts/vla_foxglove.py ~/smolvla_go2_scan_v1 --drive         # publishes /go2_01/cmd_vel
Ctrl+C stops the dog. Needs: pip install "lerobot[smolvla]" av websockets mcap-ros2-support
"""
import argparse
import asyncio
import json
import math
import os
import struct
import sys
import time

import av
import numpy as np
import torch
import websockets
from mcap_ros2._dynamic import generate_dynamic

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ros2_ws", "src", "go2_nav", "go2_nav"))
from geometry import guard, sector_min  # noqa: E402  (pure Python, no ROS)

W, H = 448, 252     # same as scripts/mcap_to_lerobot.py
TASK = "find the person lying on the floor and stop one meter in front of them"
ZERO = (0.0, 0.0, 0.0)


def twist_cdr(vx, vy, wz):
    """geometry_msgs/Twist as CDR (little endian): header + linear xyz + angular xyz."""
    return b"\x00\x01\x00\x00" + struct.pack("<6d", vx, vy, 0.0, 0.0, 0.0, wz)


class Robot:
    def __init__(self, ws, ns, turn_sign=1.0):
        self.ws, self.ns, self.turn_sign = ws, ns, turn_sign   # -1 only for a dog that turns right on +wz
        self.codec = av.CodecContext.create("h264", "r")
        self.frame = self.scan = self.odom = None      # odom: (x, y, yaw) from the dog's own legs + IMU
        self.frame_t = self.scan_t = 0.0
        self.subs, self.dec = {}, {}

    async def setup(self, drive):
        want = {f"{self.ns}/camera/video/h264", f"{self.ns}/scan", f"{self.ns}/odom"}
        while len(self.subs) < len(want):
            m = await self.ws.recv()
            if isinstance(m, bytes):
                continue
            m = json.loads(m)
            if m.get("op") != "advertise":
                continue
            for c in m["channels"]:
                if c["topic"] in want and c["topic"] not in self.subs.values():
                    sid = len(self.subs) + 1
                    self.subs[sid] = c["topic"]
                    self.dec[sid] = generate_dynamic(c["schemaName"], c["schema"])[c["schemaName"]]
                    await self.ws.send(json.dumps({"op": "subscribe",
                                                   "subscriptions": [{"id": sid, "channelId": c["id"]}]}))
        if drive:
            await self.ws.send(json.dumps({"op": "advertise", "channels": [{
                "id": 1, "topic": f"{self.ns}/cmd_vel", "encoding": "cdr",
                "schemaName": "geometry_msgs/msg/Twist"}]}))

    async def receive(self):
        async for m in self.ws:
            if not isinstance(m, bytes) or m[0] != 0x01:
                continue
            sid = struct.unpack_from("<I", m, 1)[0]
            msg = self.dec[sid](m[13:])
            if self.subs[sid].endswith("/scan"):
                self.scan, self.scan_t = msg, time.monotonic()
                continue
            if self.subs[sid].endswith("/odom"):
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                self.odom = np.array([p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))])
                continue
            try:
                for p in self.codec.parse(bytes(msg.data)):
                    for fr in self.codec.decode(p):
                        self.frame = fr.to_ndarray(width=W, height=H, format="rgb24")
                        self.frame_t = time.monotonic()
            except av.error.InvalidDataError:      # packets before the first keyframe
                pass

    def obstacle(self, vx, vy):
        s = self.scan
        if s is None or math.hypot(vx, vy) < 1e-3:
            return float("inf")
        return sector_min(s.ranges, s.angle_min, s.angle_increment, math.atan2(vy, vx),
                          math.radians(35), s.range_min, s.range_max)

    async def send(self, a):
        await self.ws.send(b"\x01" + struct.pack("<I", 1) + twist_cdr(a[0], a[1], self.turn_sign * a[2]))


def approach_cmd(boxes, stop_area, v=0.3, k_turn=1.5):
    """Person boxes (x1, y1, x2, y2) as fractions of the image -> (vx, vy, wz), area of the biggest.
    Turn to centre the biggest person, walk when roughly centred, stop once the box is big (close)."""
    if not boxes:
        return ZERO, 0.0
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    area = (x2 - x1) * (y2 - y1)
    err = 0.5 - (x1 + x2) / 2              # > 0: person left of centre -> turn left (+wz)
    if area >= stop_area:
        return ZERO, area
    v = v if area < stop_area / 2 else v / 2      # slow down for the last part
    return (v if abs(err) < 0.15 else 0.0, 0.0, k_turn * err), area


def load(model, replan, steps):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    p = SmolVLAPolicy.from_pretrained(model).to(dev)
    p.train(False)
    p.config.n_action_steps = replan     # replan often instead of 50 steps open loop
    p.config.num_steps = steps           # flow-matching steps: fewer is faster
    pre, post = make_pre_post_processors(p.config, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": dev}})
    p.reset()
    return p, pre, post, dev


def infer(policy, post, x):
    with torch.inference_mode():
        return post(policy.select_action(x))


def above_floor(b, far_area=0.15, far_top=0.3):
    """A far (small) box that reaches the top of the image cannot be someone lying on the floor: the camera is
    ~35 cm up, so they show below the horizon. A jacket on a chair or a standing person does reach the top
    (run_1210_144012: such boxes scored lying 0.83 in 6 frames in a row; the real person's far boxes start at 0.43)."""
    return (b[2] - b[0]) * (b[3] - b[1]) < far_area and b[1] < far_top


def is_lying(clf, frame, b, min_conf=0.6):
    """Crop the normalised box (+10% margin) out of the RGB frame and ask the posture classifier."""
    if above_floor(b):
        return False
    h, w = frame.shape[:2]
    bw, bh = b[2] - b[0], b[3] - b[1]
    x1, y1 = int(max(0, b[0] - .1 * bw) * w), int(max(0, b[1] - .1 * bh) * h)
    x2, y2 = int(min(1, b[2] + .1 * bw) * w), int(min(1, b[3] + .1 * bh) * h)
    p = clf(frame[y1:y2, x1:x2, ::-1], verbose=False)[0].probs   # ultralytics wants BGR arrays
    return clf.names[p.top1] == "lying" and float(p.top1conf) >= min_conf


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="")
    ap.add_argument("--robot", default="10.32.1.59")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--drive", action="store_true", help="publish commands (default: log only)")
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--max-v", type=float, default=0.3)
    ap.add_argument("--max-w", type=float, default=0.5)
    ap.add_argument("--stop-at", type=float, default=0.75)   # same as robot.launch.py
    ap.add_argument("--slow-at", type=float, default=1.3)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--turn-sign", type=float, default=1.0, help="+1: +wz turns left (ROS, our go2_01); -1 if wired the other way")
    ap.add_argument("--approach", metavar="YOLO_PT", help="no VLA: walk to the nearest person (YOLO person boxes)")
    ap.add_argument("--stop-area", type=float, default=0.4, help="approach: stop when the box covers this much")
    ap.add_argument("--any-pose", action="store_true",
                    help="approach: also go to standing people (default: only lying ones, wider than tall)")
    ap.add_argument("--posture", metavar="CLS_PT",
                    help="approach: only go to people this lying/sitting/standing classifier calls lying")
    ap.add_argument("--search-w", type=float, default=0.3, help="approach: turn rate (rad/s) while nobody is seen")
    ap.add_argument("--search-time", type=float, default=120.0, help="approach: give up searching after this (s)")
    ap.add_argument("--conf", type=float, default=0.3, help="approach: detector confidence threshold")
    ap.add_argument("--speed", type=float, default=0.3, help="approach: walking speed (m/s), half of it near the person")
    ap.add_argument("--wander", type=float, default=5.0,
                    help="approach: after a full turn with nobody seen, walk straight this long (s), then look again")
    a = ap.parse_args()

    t = time.monotonic()
    if a.approach:
        from ultralytics import YOLO
        yolo, dev = YOLO(os.path.expanduser(a.approach)), "mps" if torch.backends.mps.is_available() else "cpu"
        clf = YOLO(os.path.expanduser(a.posture)) if a.posture else None
    else:
        policy, pre, post, dev = load(os.path.expanduser(a.model), a.replan, a.steps)
    print(f"{'approach' if a.approach else 'model'} on {dev} in {time.monotonic() - t:.0f} s, {'DRIVING' if a.drive else 'DRY RUN (log only)'}")

    async with websockets.connect(f"ws://{a.robot}:8765", max_size=None,
                                  subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"]) as ws:
        bot = Robot(ws, a.ns, a.turn_sign)
        await bot.setup(a.drive)
        rx = asyncio.create_task(bot.receive())
        prev, n, zeros, area = ZERO, 0, 0, 0.0
        start, last_seen, arrived, close = time.monotonic(), -1e9, False, 0
        fwd_since, fwd_area, turn_dir = None, 0.0, 1.0
        try:
            while True:
                t0 = time.monotonic()
                if bot.frame is None or t0 - bot.frame_t > 0.5:
                    if n % 10 == 0:
                        print("waiting for camera frames")
                    if not a.approach:
                        policy.reset()
                    act, lat = ZERO, 0.0
                elif a.approach:
                    r = yolo(bot.frame[:, :, ::-1], classes=[0], conf=a.conf, verbose=False, device=dev)[0]
                    boxes = [tuple(b) for b in r.boxes.xyxyn.tolist()]
                    if clf and not a.any_pose:        # lying = what the posture classifier says
                        boxes = [b for b in boxes if is_lying(clf, bot.frame, b)]
                    elif not a.any_pose:              # lying = wider than tall in pixels; skips the spotters
                        boxes = [b for b in boxes if (b[2] - b[0]) * W > (b[3] - b[1]) * H]
                    act, area = approach_cmd(boxes, a.stop_area, v=a.speed)
                    close = close + 1 if area >= a.stop_area else 0
                    if area:
                        last_seen = t0
                        if abs(act[2]) > 0.05:
                            turn_dir = math.copysign(1.0, act[2])   # search the way the person was last seen
                    if arrived:                       # stay stopped once there
                        act = ZERO
                    elif close >= 3:                  # close in 3 frames in a row, not one flicker
                        arrived = True
                        print(f"FOUND YOU: stopped, boxes {[[round(v, 2) for v in bx] for bx in boxes]}")
                        r.save(filename=f"found_{time.strftime('%H%M%S')}.jpg")   # what it stopped at
                    elif not area and t0 - last_seen > 1.0:   # nobody for 1 s: turn on the spot to look
                        searching = t0 - max(start, last_seen)
                        turn = 2 * math.pi / a.search_w            # one full turn
                        walk = (searching % (turn + a.wander)) >= turn
                        act = ZERO if searching > a.search_time else (a.speed, 0.0, 0.0) if walk else (0.0, 0.0, turn_dir * a.search_w)
                    # walking but the person does not get bigger: the robot's own obstacle avoidance holds it
                    if act[0] > 0 and fwd_since is None:
                        fwd_since, fwd_area = t0, area
                    elif act[0] > 0 and t0 - fwd_since > 4.0:
                        if area < fwd_area * 1.1:
                            arrived, act = True, ZERO
                            print(f"ARRIVED: obstacle avoidance holds it in front of the person (box {area:.2f})")
                            r.save(filename=f"found_{time.strftime('%H%M%S')}.jpg")
                        fwd_since, fwd_area = t0, area
                    elif act[0] <= 0:
                        fwd_since = None
                    lat = time.monotonic() - t0
                else:
                    img = torch.from_numpy(bot.frame).permute(2, 0, 1).float() / 255.0
                    x = pre({"observation.images.camera1": img,
                             "observation.state": torch.tensor(prev, dtype=torch.float32), "task": a.task})
                    act = await asyncio.to_thread(infer, policy, post, x)   # camera keeps decoding meanwhile
                    act = tuple(float(v) for v in act.float().cpu().numpy().reshape(-1)[:3])
                    lat = time.monotonic() - t0
                now = time.monotonic()
                out = guard(*act, estop=False, cmd_age=0.0, scan_age=now - bot.scan_t,
                            obstacle=bot.obstacle(act[0], act[1]), max_v=a.max_v, max_w=a.max_w,
                            stop_at=a.stop_at, slow_at=a.slow_at, scan_timeout=1.0)
                if a.drive and (any(out) or zeros < 5):        # a few zeros, then stay quiet
                    await bot.send(out)
                zeros = 0 if any(out) else zeros + 1
                prev, n = act, n + 1
                if n % 10 == 0:
                    if a.approach:
                        print("ARRIVED" if arrived else f"person box {area:.2f}" if area else
                              "no person, wandering" if act[0] > 0 else "no person, searching", end=" | ")
                    print(f"model vx {act[0]:+.2f} vy {act[1]:+.2f} wz {act[2]:+.2f} -> {'sent' if a.drive else 'would send'} "
                          f"{out[0]:+.2f} {out[1]:+.2f} {out[2]:+.2f}  ({lat * 1000:.0f} ms)")
                await asyncio.sleep(max(0.0, 1.0 / a.rate - (time.monotonic() - t0)))
        finally:
            if a.drive:
                for _ in range(3):
                    await bot.send(ZERO)
            rx.cancel()


if __name__ == "__main__":
    assert approach_cmd([], 0.25) == (ZERO, 0.0)
    assert approach_cmd([(0.0, 0.4, 0.2, 0.6)], 0.25)[0][2] > 0      # person on the left -> turn left
    assert approach_cmd([(0.45, 0.4, 0.55, 0.6)], 0.25)[0][0] == 0.3  # centred and far -> walk
    assert approach_cmd([(0.3, 0.4, 0.7, 0.8)], 0.25)[0][0] == 0.15   # nearly there -> slower
    assert approach_cmd([(0.0, 0.0, 1.0, 0.5)], 0.25)[0] == ZERO      # close -> stop
    assert len(twist_cdr(0.1, 0, 0.2)) == 52 and struct.unpack("<6d", twist_cdr(0.1, 0, 0.2)[4:])[5] == 0.2
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("stopped")
