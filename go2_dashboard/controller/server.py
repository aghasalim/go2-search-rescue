#!/usr/bin/env python3
"""Phone/iPad controller for the Go2: SKELETON (stub robot; the UI, API and safety logic are real).

Serves index.html, the new dashboard (../dashboard/dist, built with `npm run build`) at /dash/, and a small
HTTP API. `Robot` below only prints and fakes camera/LiDAR/autonomy; each of its methods is the one place to
wire the real Go2 (README.md lists the go2_ros2_sdk topics and ids).
Standard library only, so it runs as is in the robot's ROS container, in WSL or on a laptop.

  python3 server.py                      # then open http://<LAN IP>:8080 on the phone/iPad
  python3 server.py --token abc123       # then open http://<LAN IP>:8080/?t=abc123 (dashboard: /dash/?t=abc123)
  python3 server.py --selftest
"""
import argparse
import hmac
import json
import math
import mimetypes
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
DIST = (HERE.parent / "dashboard" / "dist").resolve()
mimetypes.add_type("text/javascript", ".js")  # module scripts need a JS type; some systems map .js to text/plain
MAX_V, MAX_W = 1.0, 1.5   # hard caps in m/s and rad/s, whatever the page sends
WATCHDOG_S = 0.5          # no /cmd for this long while moving -> stop (phone locked, Wi-Fi drop, tab closed)
ACTIONS = {"stop", "resume", "damp", "stand_up", "lie_down", "recovery", "sit", "hello"}
LATCHING = {"stop", "damp"}  # these block driving until "resume"
AUTO_OPS = {"pause", "resume", "start", "manual", "goto_person", "return_to_entrance", "explore"}  # orders for the SmolVLA runner


class Robot:
    """STUB. Replace each method body with the real Go2 call (README.md, "Wiring the robot")."""

    def __init__(self):
        self.vel = (0.0, 0.0, 0.0)
        self.posture = "standing"
        self.jpeg = HERE.parent / "perception" / "test_coco_baseline.jpg"  # placeholder camera frame
        now = time.monotonic()
        self.auto = {"mode": "auto", "decision": "FRONTIER_1", "t0": now, "since": now}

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
        """Newest camera frame as JPEG bytes, or None."""
        return self.jpeg.read_bytes() if self.jpeg.exists() else None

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
        return {"link": "stub", "posture": self.posture, "battery": None}

    def autonomy(self):
        """SmolVLA runner state for GET /autonomy: mode auto/paused/manual, its current action, seconds without progress.
        STUB: walks FRONTIER_1..3 and is 'stuck' for the last 15 s of every minute, so the dashboard's alerts can be
        tried without a robot. Real: the runner's last status message (it does not exist yet, docs/DASHBOARD.md)."""
        a, now = self.auto, time.monotonic()
        t = now - a["t0"]
        if a["mode"] == "auto" and a["decision"].startswith("FRONTIER_"):
            a["decision"] = f"FRONTIER_{int(t // 20) % 3 + 1}"
        stuck = max(0.0, t % 60 - 45) if a["mode"] == "auto" else 0.0
        return {"mode": a["mode"], "decision": a["decision"], "since_s": round(now - a["since"], 1),
                "stuck_s": round(stuck, 1), "episode_s": round(t, 1)}

    def autonomy_op(self, op, **kw):
        """An order for the SmolVLA runner, one of AUTO_OPS (goto_person has id=, explore has x=, y= in the map frame)."""
        print(f"autonomy {op} {kw or ''}".rstrip(), flush=True)
        a = self.auto
        a["since"] = time.monotonic()
        if op in ("pause", "manual"):
            a["mode"] = "paused" if op == "pause" else "manual"
        else:
            a["mode"] = "auto"
            a["decision"] = {"goto_person": "APPROACH_PERSON", "return_to_entrance": "RETURN_TO_ENTRANCE",
                             "explore": "FRONTIER_1"}.get(op, a["decision"])


class Controller:
    """Clamps commands, latches STOP, and stops the robot when the phone goes quiet."""

    def __init__(self, robot):
        self.robot = robot
        self.lock = threading.Lock()
        self.stopped = False
        self.moving = False
        self.last_cmd = 0.0

    def cmd(self, vx, vy, wz):
        vx, vy = (max(-MAX_V, min(MAX_V, v)) for v in (vx, vy))
        wz = max(-MAX_W, min(MAX_W, wz))
        with self.lock:
            if self.stopped:
                return False
            self.robot.move(vx, vy, wz)
            self.moving = (vx, vy, wz) != (0, 0, 0)
            self.last_cmd = time.monotonic()
            if self.moving and self.robot.autonomy()["mode"] != "manual":
                self.robot.autonomy_op("manual")  # a hand on the stick takes over from the AI
            return True

    def act(self, name):
        with self.lock:
            if name == "resume":
                self.stopped = False
                return
            if name in LATCHING:
                self.stopped, self.moving = True, False
                self.robot.move(0.0, 0.0, 0.0)
                if self.robot.autonomy()["mode"] == "auto":
                    self.robot.autonomy_op("pause")  # so "resume" does not hand the robot straight back to the AI
            self.robot.action(name)

    def order(self, op, **kw):
        """Order for the AI. While STOP is latched only pause/manual are taken: resume driving first."""
        with self.lock:
            if self.stopped and op not in ("pause", "manual"):
                return False
            self.robot.autonomy_op(op, **kw)
            return True

    def autonomy(self):
        with self.lock:
            return self.robot.autonomy()

    def tick(self):
        """Every 0.1 s from a thread."""
        with self.lock:
            if self.stopped:
                # real robot: keeps our high-priority twist_mux input busy, so scripts on /cmd_vel stay locked out
                self.robot.move(0.0, 0.0, 0.0)
            elif self.moving and time.monotonic() - self.last_cmd > WATCHDOG_S:
                print("watchdog: no command from the phone for 0.5 s, stopping", flush=True)
                self.moving = False
                self.robot.move(0.0, 0.0, 0.0)
                self.robot.action("stop")


def parse_autonomy(body):
    """POST /autonomy body -> (op, kwargs); ValueError if anything is off."""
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
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _static(self, rel):
        """Built dashboard files. No token needed: they hold no data, and the page sends ?t= with every API call."""
        f = (DIST / (rel or "index.html")).resolve()
        if DIST not in f.parents or not f.is_file():
            return self._send(404, b"not found (build it: cd dashboard; npm run build)", "text/plain")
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
        elif path == "/state":
            self._json({"stopped": c.stopped, "moving": c.moving, "robot": c.robot.state()})
        elif path == "/autonomy":
            self._json(c.autonomy())
        elif path == "/lidar":
            self._json({"points": c.robot.lidar_xy()})
        elif path == "/camera.mjpg":
            self._mjpeg()
        else:
            self._send(404, b"not found", "text/plain")

    def _mjpeg(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                jpg = self.ctrl.robot.camera_jpeg()
                if jpg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n"
                                     % (len(jpg), jpg))
                time.sleep(0.1)
        except ConnectionError:  # tab closed (Windows raises ConnectionAbortedError)
            pass

    def do_POST(self):
        if not self._allowed():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 1024:
                raise ValueError("body must be 1-1024 bytes")
            body = json.loads(self.rfile.read(n))
            path = urlparse(self.path).path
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

    # autonomy: STOP pauses the AI, orders wait for "resume", a hand on the stick takes over
    c.act("resume")
    assert c.order("resume") and c.autonomy()["mode"] == "auto"
    c.act("stop")
    assert c.autonomy()["mode"] == "paused", "STOP pauses the AI"
    assert not c.order("resume") and not c.order("goto_person", id=1), "no AI orders while STOP is latched"
    c.act("resume")
    assert c.autonomy()["mode"] == "paused", "resume driving does not restart the AI"
    assert c.order("goto_person", id=2) and c.autonomy()["decision"] == "APPROACH_PERSON"
    assert c.cmd(0.3, 0, 0) and c.autonomy()["mode"] == "manual", "driving by hand takes over"
    assert parse_autonomy({"op": "goto_person", "id": 3}) == ("goto_person", {"id": 3})
    assert parse_autonomy({"op": "explore", "x": "1.5", "y": 2}) == ("explore", {"x": 1.5, "y": 2.0})
    for bad in ({"op": "fly"}, {"op": "goto_person"}, {"op": "goto_person", "id": True},
                {"op": "explore", "x": "nan", "y": 0}, {"op": "explore", "x": 1}):
        try:
            parse_autonomy(bad)
        except (ValueError, KeyError):
            continue
        raise AssertionError(f"accepted {bad}")
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default="", help="require ?t=TOKEN in the page URL (else anyone on the Wi-Fi can drive)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    ctrl = Controller(Robot())
    Handler.ctrl, Handler.token = ctrl, a.token

    def watchdog():
        while True:
            ctrl.tick()
            time.sleep(0.1)

    threading.Thread(target=watchdog, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    srv.daemon_threads = True
    print(f"Go2 controller: open http://{lan_ip()}:{a.port}/{'?t=' + a.token if a.token else ''} "
          "on the phone/iPad (same Wi-Fi). Ctrl+C quits.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.act("stop")  # never leave the robot walking when the server goes away


if __name__ == "__main__":
    main()
