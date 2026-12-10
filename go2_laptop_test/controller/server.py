#!/usr/bin/env python3
"""Phone/iPad controller for the Go2: SKELETON (stub robot; the UI, API and safety logic are real).

Serves index.html, the new dashboard (go2_dashboard/dashboard/dist, or $DASH_DIST) at /dash/, the LiDAR map laptop
(perception/lidar_map.py on this machine) at /map/, and a small HTTP API. `Robot` below only prints and fakes camera/LiDAR;
each of its methods is the one place to wire the real Go2 (README.md lists the go2_ros2_sdk topics and ids).
The AI pilot (pilot.py) runs in here too and only ever drives through `Controller`: STOP, Pause AI and a hand on the
stick always win. It waits for "Resume AI" on the dashboard; --no-ai leaves it out.
Standard library only, so it runs as is in the robot's ROS container, in WSL or on a laptop.

  python3 server.py                      # then open http://<LAN IP>:8080 on the phone/iPad
  python3 server.py --token abc123       # then open http://<LAN IP>:8080/?t=abc123
  python3 server.py --ros --token abc123 # the real lab Go2 over ROS 2 (RosRobot); use run_on_laptop.sh
  STUB_PERSON=lying python3 server.py    # stub with a fake lying person in view, to try the AI without a robot
  python3 server.py --selftest
"""
import argparse
import hmac
import json
import math
import mimetypes
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

from pilot import EXPLORE_NEAR, GOING, SPEED_RANGE, Pilot

HERE = Path(__file__).resolve().parent
DIST = Path(os.environ.get("DASH_DIST") or HERE.parents[1] / "go2_dashboard" / "dashboard" / "dist").resolve()
mimetypes.add_type("text/javascript", ".js")  # module scripts need a JS type; some systems map .js to text/plain
MAX_V, MAX_W = 1.0, 1.5   # hard caps in m/s and rad/s, whatever the page sends
WATCHDOG_S = 0.5          # no /cmd for this long while moving -> stop (phone locked, Wi-Fi drop, tab closed)
ACTIONS = {"stop", "resume", "damp", "stand_up", "lie_down", "recovery", "sit", "hello"}
LATCHING = {"stop", "damp"}  # these block driving until "resume"
AUTO_OPS = {"pause", "resume", "start", "manual", "goto_person", "return_to_entrance", "explore"}  # dashboard orders for the AI
# start = resume with a new mission clock: the dashboard's Start search sends it after "New map from here"
MAP_URL = os.environ.get("MAP_URL", "http://127.0.0.1:8081")  # perception/lidar_map.py, same machine
VLA_FRESH_S = 0.5            # a SmolVLA move older than this is not used


class Robot:
    """STUB. Replace each method body with the real Go2 call (README.md, "Wiring the robot")."""

    def __init__(self):
        self.vel = (0.0, 0.0, 0.0)
        self.posture = "standing"
        self.jpeg = HERE.parent / "perception" / "test_coco_baseline.jpg"  # placeholder camera frame
        self.still = None

    def move(self, vx, vy, wz):
        """Velocity in the robot frame: vx forward, vy left (m/s), wz counter-clockwise (rad/s).
        Called ~10 Hz while driving, and every 0.1 s with zeros while STOP is latched."""
        if (vx, vy, wz) != self.vel:
            print(f"move   vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}", flush=True)
        self.vel = (vx, vy, wz)

    def action(self, name):
        """One of ACTIONS except "resume"."""
        print(f"action {name}", flush=True)
        self.posture = {"damp": "motors off", "lie_down": "lying", "sit": "sitting",
                        "stand_up": "standing", "recovery": "standing"}.get(name, self.posture)

    def camera_jpeg(self):
        """Newest camera frame as JPEG bytes, or None. The same bytes object until there is a new frame:
        the camera stream sends each frame once."""
        if self.still is None and self.jpeg.exists():
            self.still = self.jpeg.read_bytes()
        return self.still

    def raw_jpeg(self):
        """Newest camera frame without the detector's drawings (for ai/smolvla_driver.py), JPEG bytes or None."""
        return self.camera_jpeg()

    def persons(self):
        """People the detector sees now: [((x1, y1, x2, y2) as fractions of the image, posture)].
        Stub: nobody, or one fake person ahead with STUB_PERSON=lying (or sitting, standing)."""
        p = os.environ.get("STUB_PERSON")
        return [((0.42, 0.55, 0.58, 0.7), p)] if p else []

    def lidar_xy(self):
        """Obstacle points [[x, y], ...] in metres, robot frame (x forward, y left). Fake: a 8 x 4.5 m room."""
        pts = []
        for i in range(81):
            pts += [[-3 + i / 10, 2.5], [-3 + i / 10, -2.0]]
        for i in range(46):
            pts += [[-3.0, -2 + i / 10], [5.0, -2 + i / 10]]
        return pts

    def state(self):
        """Shown in the page header. link: how the server's connection to the robot is ("stub", "ok", ...)."""
        return {"link": "stub", "posture": self.posture, "battery": 80}  # fake, like the camera and LiDAR

    def close(self):
        """Called once when the server quits, after the final stop."""


class RosRobot(Robot):
    """The Howest lab Go2 over ROS 2 (its driver runs on the robot; this runs in Docker on the laptop).
    Moves on NS/cmd_vel, postures on the driver's NS/cmd/sport (String), camera = the detector's annotated
    picture (perception/run_on_laptop.sh) or else the live H.264 camera, LiDAR = NS/scan, battery = NS/battery."""

    # shortcut: names assumed from go2_ros2_sdk's robot_commands.py; check NS/vendor/responses after the first try
    SPORT = {"stop": ["StopMove"], "damp": ["Damp"], "stand_up": ["StandUp", "BalanceStand"], "lie_down": ["StandDown"],
             "recovery": ["RecoveryStand"], "sit": ["Sit"], "hello": ["Hello"]}

    def __init__(self, ns="/go2_01"):
        super().__init__()
        import av, cv2, rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from foxglove_msgs.msg import CompressedVideo
        from geometry_msgs.msg import Twist
        from sensor_msgs.msg import BatteryState, CompressedImage, LaserScan
        from std_msgs.msg import String
        self.av, self.cv2, self.Twist, self.String = av, cv2, Twist, String
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # keep ROS alive on Ctrl+C so the final stop still goes out
        self.node = rclpy.create_node("go2_phone_controller")
        self.pub_vel = self.node.create_publisher(Twist, f"{ns}/cmd_vel", 10)
        self.pub_sport = self.node.create_publisher(String, f"{ns}/cmd/sport", 10)
        self.jpeg = self.raw = self.scan = self.battery = self.enc_src = self.enc = None
        self.jpeg_t = self.battery_t = self.dets_t = 0.0
        self.dets = []
        av.logging.set_level(av.logging.FATAL)  # no "no frame!" spam before the first keyframe
        self.decoder = av.CodecContext.create("h264", "r")
        sub = lambda typ, topic, cb: self.node.create_subscription(typ, f"{ns}/{topic}", cb, qos_profile_sensor_data)
        sub(CompressedImage, "perception/annotated/compressed", self._on_jpeg)
        sub(CompressedVideo, "camera/video/h264", self._on_video)
        sub(LaserScan, "scan", lambda m: setattr(self, "scan", m))
        sub(BatteryState, "battery", self._on_battery)
        sub(String, "perception/persons_json", self._on_persons)  # perception/run_on_laptop.sh (PREFIX=NS/perception)
        self.rclpy, self.executor = rclpy, SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin_thread.start()

    def close(self):  # stop the ROS thread first, else the process aborts at exit ("terminate called")
        self.executor.shutdown()
        self.spin_thread.join(timeout=2.0)
        self.node.destroy_node()
        self.rclpy.shutdown()

    def _on_jpeg(self, m):
        self.jpeg, self.jpeg_t = bytes(m.data), time.monotonic()

    def _on_video(self, m):
        try:  # every packet must be decoded in order; only the newest picture is kept
            for f in self.decoder.decode(self.av.Packet(bytes(m.data))):
                self.raw = f.to_ndarray(format="bgr24")
        except self.av.error.FFmpegError:  # joined mid-stream: recovers at the next keyframe
            pass

    def _on_persons(self, m):
        try:
            d = json.loads(m.data)
            w, h = float(d["width"]), float(d["height"])
            self.dets = [((p["box"][0] / w, p["box"][1] / h, p["box"][2] / w, p["box"][3] / h), p["posture"])
                         for p in d["persons"]]
            self.dets_t = time.monotonic()
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError):
            pass

    def persons(self):
        return self.dets if time.monotonic() - self.dets_t < 1.0 else []  # detector stopped: nobody

    def _on_battery(self, m):
        self.battery, self.battery_t = round(100 * m.percentage), time.monotonic()

    def move(self, vx, vy, wz):
        was_moving = self.vel != (0.0, 0.0, 0.0)
        super().move(vx, vy, wz)
        msg = self.Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = float(vx), float(vy), float(wz)
        self.pub_vel.publish(msg)
        if was_moving and (vx, vy, wz) == (0.0, 0.0, 0.0):
            self._sport("StopMove")  # go2_ros2_sdk ignores all-zero twists, so stop explicitly as well

    def action(self, name):
        super().action(name)
        for i, cmd in enumerate(self.SPORT.get(name, [])):
            threading.Timer(1.5 * i, self._sport, args=(cmd,)).start()  # StandUp, then BalanceStand (walking needs it)

    def _sport(self, cmd):
        print(f"sport  {cmd}", flush=True)
        self.pub_sport.publish(self.String(data=cmd))

    def camera_jpeg(self):
        if self.jpeg and time.monotonic() - self.jpeg_t < 1.0:  # detector running: its picture with boxes
            return self.jpeg
        raw = self.raw
        if raw is not None and raw is not self.enc_src:  # encode each new frame once, not every 0.1 s per viewer
            self.enc_src, self.enc = raw, self.cv2.imencode(".jpg", raw, [self.cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        return self.enc if raw is not None else None

    def raw_jpeg(self):
        raw = self.raw
        return None if raw is None else self.cv2.imencode(".jpg", raw, [self.cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def lidar_xy(self):
        s = self.scan  # frame go2_01/base_link: x forward, y left, like the page
        if s is None:
            return []
        return [[round(r * math.cos(s.angle_min + i * s.angle_increment), 3), round(r * math.sin(s.angle_min + i * s.angle_increment), 3)]
                for i, r in enumerate(s.ranges) if math.isfinite(r) and 0.05 < r < 20.0]

    def state(self):
        fresh = time.monotonic() - self.battery_t < 2.0
        return {"link": "ok" if fresh else "no data from robot", "posture": self.posture, "battery": self.battery if fresh else None}


class Controller:
    """Clamps commands, latches STOP, stops the robot when the phone goes quiet, and decides when the AI may drive.

    The AI pilot only proposes moves: ai_tick() sends one only while mode is "auto" and STOP is not latched.
    STOP, a posture button and Pause AI pause it; any stick or key move by hand takes over (mode "manual") at once.
    After STOP the AI stays paused until "Resume AI"."""

    def __init__(self, robot, ai=True):
        self.robot = robot
        self.lock = threading.Lock()
        self.stopped = False
        self.moving = False
        self.last_cmd = 0.0
        self.pilot = Pilot() if ai else None
        self.mode, self.decision, self.stuck = "paused", "READY", 0.0   # the AI waits for "Resume AI"
        self.since, self.t0 = time.monotonic(), None                    # t0: first "Resume AI" (mission clock)
        self.gen, self.task = 0, None   # gen bumps on every mode change; task = (target,) for the pilot's next step
        self.vla = (0.0, None)          # (time, (vx, vy, wz)): last move suggested by ai/smolvla_driver.py
        self.map = None                 # last /state of the map laptop (map_poll thread), None if not reachable

    def _set_mode(self, mode, decision=None):
        """Under the lock. Leaving "auto" stops the AI's move at once."""
        if self.mode == "auto" and mode != "auto" and self.moving:
            self.robot.move(0.0, 0.0, 0.0)
            self.moving = False
        self.mode, self.since, self.stuck, self.gen = mode, time.monotonic(), 0.0, self.gen + 1
        self.decision = decision or self.decision

    def cmd(self, vx, vy, wz):
        """A move by hand (sticks, keys)."""
        vx, vy = (max(-MAX_V, min(MAX_V, v)) for v in (vx, vy))
        wz = max(-MAX_W, min(MAX_W, wz))
        hand = (vx, vy, wz) != (0, 0, 0)
        with self.lock:
            if self.stopped:
                return False
            if self.mode == "auto" and not hand:
                return True                  # a stick at rest (the zero sent on release) must not stop the AI
            if hand and self.pilot and self.mode != "manual":
                self._set_mode("manual")     # a hand on the stick takes over from the AI
            self.robot.move(vx, vy, wz)
            self.moving = hand
            self.last_cmd = time.monotonic()
            return True

    def act(self, name):
        with self.lock:
            if name == "resume":
                self.stopped = False
                return
            if self.mode == "auto":
                self._set_mode("paused")     # STOP and posture buttons pause the AI; releasing STOP keeps it paused
            if name in LATCHING:
                self.stopped, self.moving = True, False
                self.robot.move(0.0, 0.0, 0.0)
            self.robot.action(name)

    def target_of(self, op, id=None, x=None, y=None):
        """Map position for an order, from the map laptop's last /state; None if it is not known there."""
        v = (self.map or {}).get("view") or {}
        if op == "goto_person":
            p = next((p for p in v.get("people", []) if p.get("id") == id), None)
            return ("person", (p["x"], p["y"]), 1.0) if p else None
        if op == "return_to_entrance":
            return ("entrance", tuple(v["start"]), 0.3) if v.get("start") else None
        return ("explore", (x, y), EXPLORE_NEAR)

    def order(self, op, **kw):
        """An order for the AI from the dashboard. While STOP is latched only pause/manual are taken: resume first."""
        if self.pilot is None:
            return False
        target = self.target_of(op, **kw) if op in ("goto_person", "return_to_entrance", "explore") else None
        if op in ("goto_person", "return_to_entrance") and target is None:
            return False
        print(f"order  {op} {kw or ''}".rstrip(), flush=True)
        with self.lock:
            if self.stopped and op not in ("pause", "manual"):
                return False
            if op in ("pause", "manual"):
                self._set_mode("paused" if op == "pause" else "manual")
                return True
            self._set_mode("auto", "SEARCH" if target is None else GOING[target[0]])
            self.task = (target,)            # the pilot thread starts it at its next step
            self.t0 = time.monotonic() if op == "start" else self.t0 or time.monotonic()
            return True

    def autonomy(self):
        """GET /autonomy for the dashboard; None without the AI (the dashboard then shows NO AI)."""
        if self.pilot is None:
            return None
        with self.lock:
            now = time.monotonic()
            return {"mode": self.mode, "decision": self.decision, "since_s": round(now - self.since, 1),
                    "stuck_s": self.stuck if self.mode == "auto" else 0.0,
                    "episode_s": round(now - self.t0, 1) if self.t0 else 0.0,
                    "searched": self.pilot.coverage,   # share of the reachable floor the camera has seen
                    "vla": self.pilot.grid is None,    # the pilot would use SmolVLA's move: no map in this search
                    "speed": self.pilot.speed}         # AI speed, times the pilot's 0.3 m/s / 0.5 rad/s

    def suggest(self, vx, vy, wz):
        """A search move from ai/smolvla_driver.py; the pilot uses it only while searching, through its obstacle rule."""
        self.vla = (time.monotonic(), (vx, vy, wz))
        return self.mode

    def ai_tick(self):
        """Every 0.1 s from a thread: one pilot step; its move is sent only while the AI is in charge."""
        with self.lock:
            if self.pilot is None or self.mode != "auto" or self.stopped:
                return
            gen, task, self.task = self.gen, self.task, None
        now = time.monotonic()
        if task:
            self.pilot.reset(task[0], now)
        m, (t, vla) = self.map or {}, self.vla
        pose, view = (tuple(m["robot"]) if m.get("robot") else None), m.get("view") or {}
        cmd, decision, stuck, done = self.pilot.step(now, self.robot.persons(), self.robot.lidar_xy(), pose,
                                                     vla if now - t < VLA_FRESH_S else None, view.get("grid"),
                                                     view.get("start"), view.get("people", ()))
        with self.lock:
            if self.gen != gen or self.mode != "auto" or self.stopped:
                return                       # paused, stopped, taken over or a new order meanwhile: drop this step
            if decision != self.decision:   # what the AI does, in the controller log
                print(f"ai     {self.decision} -> {decision} (searched {self.pilot.coverage:.0%})", flush=True)
            self.decision, self.stuck = decision, stuck
            if done:
                self._set_mode("paused", decision)   # there: wait for the rescuer
                return
            self.robot.move(*cmd)
            self.moving = cmd != (0.0, 0.0, 0.0)
            self.last_cmd = now

    def map_poll(self):
        """From the AI thread every 0.1 s: the map laptop's robot pose, map, people and start point for the AI."""
        try:
            with urlopen(MAP_URL + "/state", timeout=1.0) as r:
                self.map = json.loads(r.read())
        except (OSError, ValueError):
            self.map = None

    def tick(self):
        """Every 0.1 s from a thread."""
        with self.lock:
            if self.stopped:
                # real robot: keeps our high-priority twist_mux input busy, so scripts on /cmd_vel stay locked out
                self.robot.move(0.0, 0.0, 0.0)
            elif self.moving and time.monotonic() - self.last_cmd > WATCHDOG_S:
                print("watchdog: no move command (phone or AI) for 0.5 s, stopping", flush=True)
                self.moving = False
                self.robot.move(0.0, 0.0, 0.0)
                self.robot.action("stop")


def parse_autonomy(body):
    """POST /autonomy body -> (op, kwargs); ValueError if anything is off. Same as go2_dashboard/controller/server.py."""
    op = body.get("op")
    if op not in AUTO_OPS:
        raise ValueError(f"op must be one of {sorted(AUTO_OPS)}")
    if op == "goto_person":
        if not isinstance(body.get("id"), int) or isinstance(body["id"], bool):
            raise ValueError("goto_person needs an integer id")
        return op, {"id": body["id"]}
    if op == "explore":
        xy = [float(body[k]) for k in ("x", "y")]
        if not all(math.isfinite(v) for v in xy):
            raise ValueError("x and y must be finite")
        return op, {"x": xy[0], "y": xy[1]}
    return op, {}


class Handler(BaseHTTPRequestHandler):
    # keep-alive: the dashboard's polls reuse a connection. A new one per request costs a 1 s retry whenever its first
    # packet is lost on Wi-Fi, past the page's 1.5 s timeout: the iPad showed the link as lost
    protocol_version = "HTTP/1.1"
    timeout = 30                 # an idle or stalled connection (the iPad went away) frees its thread
    ctrl = None
    token = ""

    def log_message(self, *args):  # 10+ requests/s otherwise
        pass

    def _allowed(self):
        given = parse_qs(urlparse(self.path).query).get("t", [""])[0]
        if not self.token or hmac.compare_digest(given, self.token):
            return True
        self._send(403, b"wrong or missing ?t= token", "text/plain")
        return False

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if code >= 400:
            self.send_header("Connection", "close")  # the request body may be unread: the next request starts clean
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _static(self, rel):
        """Built dashboard files. No token needed: they hold no data, and the page sends ?t= with every API call."""
        f = (DIST / (rel or "index.html")).resolve()
        if DIST not in f.parents or not f.is_file():
            return self._send(404, b"not found (build it: cd go2_dashboard/dashboard; npm ci; npm run build)", "text/plain")
        self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/dash":  # the page loads ./assets/..., so it needs the trailing slash
            self.send_response(301)
            self.send_header("Location", "/dash/" + (f"?{u.query}" if u.query else ""))
            self.end_headers()
            return
        if u.path.startswith("/dash/"):
            return self._static(u.path[len("/dash/"):])
        if not self._allowed():
            return
        path, c = u.path, self.ctrl
        if path == "/":
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/all":  # controller + lidar_map.py dashboard side by side
            self._send(200, (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/state":
            self._json({"stopped": c.stopped, "moving": c.moving, "robot": c.robot.state()})
        elif path == "/lidar":
            self._json({"points": c.robot.lidar_xy()})
        elif path == "/camera.mjpg":
            self._mjpeg()
        elif path == "/autonomy":  # 404 without the AI: the dashboard then shows NO AI and drives by hand
            a = c.autonomy()
            self._json(a) if a else self._send(404, b"no AI (--no-ai)", "text/plain")
        elif path == "/ai/searched":  # what the AI has searched and where it goes, for the dashboard map
            sv = c.pilot.searched_view() if c.pilot else None
            self._json(sv) if sv else self._send(404, b"no AI search yet", "text/plain")
        elif path == "/frame.jpg":  # raw camera for ai/smolvla_driver.py
            jpg = c.robot.raw_jpeg()
            self._send(200, jpg, "image/jpeg") if jpg else self._send(503, b"no camera frame yet", "text/plain")
        elif path.startswith("/map/"):
            self._map()
        else:
            self._send(404, b"not found", "text/plain")

    def _map(self, body=None):
        """/map/... -> perception/lidar_map.py on this machine, so the dashboard needs one address and one access word."""
        try:
            req = Request(MAP_URL + urlparse(self.path).path[len("/map"):], data=body, method="GET" if body is None else "POST")
            with urlopen(req, timeout=10) as r:  # 10 s: "save" writes the map files
                self._send(r.status, r.read(), r.headers.get("Content-Type", "application/octet-stream"))
        except (URLError, OSError) as e:
            self._send(502, f"map laptop not reachable at {MAP_URL}: {e}".encode(), "text/plain")

    def _mjpeg(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")  # no length: the stream ends with its connection
        self.end_headers()
        try:
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
            last = None
            while True:
                jpg = self.ctrl.robot.camera_jpeg()
                if jpg and jpg is not last:  # each frame once (the detector makes ~5/s; this loop runs 20/s)
                    # the next part's header goes out right after the frame: a browser draws a frame only once the next
                    # part has begun, so this shows it now instead of when the next frame comes
                    self.wfile.write(jpg + b"\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                    last = jpg
                time.sleep(0.05)
        except OSError:  # tab closed (Windows raises ConnectionAbortedError), or the viewer stalled past `timeout`
            pass

    def do_POST(self):
        if not self._allowed():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 1024:
                raise ValueError("body must be 1-1024 bytes")
            raw = self.rfile.read(n)
            path = urlparse(self.path).path
            if path.startswith("/map/"):
                return self._map(raw)
            body = json.loads(raw)
            if path == "/cmd":
                v = [float(body[k]) for k in ("vx", "vy", "wz")]
                if not all(math.isfinite(x) for x in v):
                    raise ValueError("velocities must be finite")
                ok = self.ctrl.cmd(*v)
            elif path == "/action":
                if body.get("name") not in ACTIONS:
                    raise ValueError(f"action must be one of {sorted(ACTIONS)}")
                self.ctrl.act(body["name"])
                ok = True
            elif path == "/autonomy":
                op, kw = parse_autonomy(body)
                ok = self.ctrl.order(op, **kw)
            elif path == "/ai/speed":  # dashboard slider: {speed: 0.5..2.0} times the AI's speed caps
                s = float(body["speed"])
                if self.ctrl.pilot is None or not math.isfinite(s):
                    raise ValueError("needs the AI and a finite speed")
                with self.ctrl.lock:
                    self.ctrl.pilot.speed = min(SPEED_RANGE[1], max(SPEED_RANGE[0], s))
                ok = True
            elif path == "/ai/vla":
                v = [float(body[k]) for k in ("vx", "vy", "wz")]
                if not all(math.isfinite(x) for x in v):
                    raise ValueError("velocities must be finite")
                return self._json({"ok": True, "mode": self.ctrl.suggest(*v)})
            else:
                return self._send(404, b"not found", "text/plain")
            self._json({"ok": ok, "stopped": self.ctrl.stopped, "autonomy": self.ctrl.autonomy()})
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self._json({"ok": False, "error": str(e)}, 400)


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return "<this machine's IP>"


def selftest():
    r = Robot()
    c = Controller(r)
    assert c.cmd(9, -9, 9) and r.vel == (MAX_V, -MAX_V, MAX_W), "clamp"
    c.last_cmd -= WATCHDOG_S + 0.1
    c.tick()
    assert r.vel == (0, 0, 0) and not c.moving and not c.stopped, "watchdog stops, does not latch"
    c.act("stop")
    assert not c.cmd(0.5, 0, 0) and r.vel == (0, 0, 0), "STOP latches"
    c.act("stand_up")
    assert c.stopped, "posture actions keep the latch"
    c.act("resume")
    assert c.cmd(0.5, 0, 0) and r.vel == (0.5, 0, 0), "resume"
    c.act("damp")
    assert c.stopped and r.vel == (0, 0, 0) and r.posture == "motors off", "damp latches"
    # AI: waits for "Resume AI"; STOP, Pause AI and a hand on the stick always win; it never moves while not in charge
    c = Controller(Robot())
    r, mode = c.robot, lambda: c.autonomy()["mode"]
    c.map = {"robot": [0.0, 0.0, 0.0], "view": {"start": [0.0, 0.0], "people": [{"id": 2, "x": 3.0, "y": 0.0}]}}
    c.ai_tick()
    assert r.vel == (0, 0, 0) and mode() == "paused", "the AI waits for Resume AI"
    assert c.order("goto_person", id=2) and mode() == "auto"
    c.ai_tick()
    assert r.vel[0] > 0 and c.autonomy()["decision"] == "APPROACH_PERSON", "AI drives to person #2"
    assert c.cmd(0, 0, 0) and r.vel[0] > 0, "a stick at rest does not stop the AI"
    assert c.cmd(0, 0, 0.5) and mode() == "manual" and r.vel == (0, 0, 0.5), "a hand on the stick takes over"
    c.ai_tick()
    assert r.vel == (0, 0, 0.5), "no AI move in manual"
    assert c.order("resume") and mode() == "auto"
    c.ai_tick()
    assert r.vel != (0, 0, 0.5) and c.autonomy()["decision"] == "SEARCH", "Hand back to AI: it searches"
    assert c.order("pause") and mode() == "paused" and r.vel == (0, 0, 0), "Pause AI stops the move at once"
    t0 = c.t0
    assert c.order("start") and mode() == "auto" and c.t0 > t0, "Start search: searches, new mission clock"
    assert c.order("pause") and mode() == "paused"
    c.ai_tick()
    assert r.vel == (0, 0, 0), "no AI move while paused"
    assert c.order("goto_person", id=2)
    c.ai_tick()
    c.act("stop")
    assert c.stopped and r.vel == (0, 0, 0) and mode() == "paused", "STOP stops and pauses the AI"
    c.ai_tick()
    assert r.vel == (0, 0, 0), "no AI move while STOP is latched"
    assert not c.order("resume") and not c.order("goto_person", id=2), "orders wait until STOP is released"
    c.act("resume")
    assert mode() == "paused", "releasing STOP keeps the AI paused"
    assert not c.order("goto_person", id=9) and mode() == "paused", "unknown person: refused"
    assert c.order("goto_person", id=2)
    c.ai_tick()
    c.act("sit")
    assert mode() == "paused" and r.vel == (0, 0, 0), "a posture button pauses the AI"
    assert c.order("goto_person", id=2)
    c.ai_tick()
    c.map["robot"] = [2.1, 0.0, 0.0]
    c.ai_tick()
    a = c.autonomy()
    assert a["mode"] == "paused" and a["decision"] == "STOP_AND_REPORT" and r.vel == (0, 0, 0), "there: report, pause"
    c.order("resume")
    c.ai_tick()
    c.last_cmd -= WATCHDOG_S + 0.1   # the AI thread hangs
    c.tick()
    assert r.vel == (0, 0, 0), "the watchdog also stops a silent AI"
    assert Controller(Robot(), ai=False).autonomy() is None and not Controller(Robot(), ai=False).order("resume")
    assert parse_autonomy({"op": "goto_person", "id": 3}) == ("goto_person", {"id": 3})
    assert parse_autonomy({"op": "explore", "x": "1.5", "y": 2}) == ("explore", {"x": 1.5, "y": 2.0})
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default="", help="require ?t=TOKEN in the page URL (else anyone on the Wi-Fi can drive)")
    ap.add_argument("--ros", action="store_true", help="drive the real Go2 over ROS 2 (RosRobot) instead of the stub")
    ap.add_argument("--no-ai", action="store_true", help="no AI pilot: the dashboard shows NO AI, drive by hand only")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    ctrl = Controller(RosRobot() if a.ros else Robot(), ai=not a.no_ai)
    Handler.ctrl, Handler.token = ctrl, a.token

    quit_ = threading.Event()

    def watchdog():
        while not quit_.is_set():
            ctrl.tick()
            time.sleep(0.1)

    def ai():
        while not quit_.is_set():
            ctrl.map_poll()   # every step: a pose 1 s old made the dog turn past its heading and back
            ctrl.ai_tick()
            time.sleep(0.1)

    wd = threading.Thread(target=watchdog, daemon=True)
    wd.start()
    ai_thread = threading.Thread(target=ai, daemon=True)
    ai_thread.start()
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    srv.daemon_threads = True
    ip = os.environ.get("HOST_IP") or lan_ip()  # in Docker, lan_ip() would give the container's address
    print(f"Go2 controller{' (REAL ROBOT)' if a.ros else ' (stub)'}: open http://{ip}:{a.port}/{'?t=' + a.token if a.token else ''} "
          "on the phone/iPad (same Wi-Fi). Ctrl+C quits.", flush=True)
    print(f"Everything on one page (with perception/run_map_on_laptop.sh running): "
          f"http://{ip}:{a.port}/all{'?t=' + a.token if a.token else ''}", flush=True)
    print(f"New dashboard (map from {MAP_URL} through /map/, AI {'off' if a.no_ai else 'waits for Start search'}): "
          f"http://{ip}:{a.port}/dash/{'?t=' + a.token if a.token else ''}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.act("stop")  # never leave the robot walking when the server goes away
        time.sleep(0.3)   # give the stop time to leave before the process exits
        quit_.set()
        wd.join(timeout=1.0)  # the watchdog and the AI publish too: stop them before the ROS side closes
        ai_thread.join(timeout=2.0)
        ctrl.robot.close()


if __name__ == "__main__":
    main()
